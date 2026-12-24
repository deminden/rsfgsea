//! The on-disk redundancy cache: compatibility checks, reading and writing.

use super::expression::build_decor_cache_from_expression;
use super::formula::validate_decor_options;
use crate::core::{DecorCacheMode, DecorCorrelation, DecorOptions, DecorRedundancy, Pathway};
use crate::keyword::Keyword;
use anyhow::{Context, Result, bail};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::{fmt, fs};

pub(super) const CACHE_FORMAT: &str = "rsfgsea-decor-cache";

pub(super) const CACHE_VERSION: &str = "1";

pub(super) const GENE_ID_MODE: &str = "verbatim";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecorCacheStatus {
    Reused,
    Built,
    Rebuilt,
}

impl fmt::Display for DecorCacheStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecorCacheStatus::Reused => write!(f, "reused"),
            DecorCacheStatus::Built => write!(f, "built"),
            DecorCacheStatus::Rebuilt => write!(f, "rebuilt"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecorCacheMetadata {
    pub format: String,
    pub version: String,
    pub created_by: String,
    pub gmt_sha256: String,
    pub expression_sha256: String,
    pub correlation: DecorCorrelation,
    pub redundancy: DecorRedundancy,
    pub expression_gene_axis: String,
    pub expression_has_header: bool,
    pub gene_id_mode: String,
    pub n_pathways: usize,
    pub n_rows: usize,
}

#[derive(Debug, Clone)]
pub struct DecorPathwayScores {
    pub genes: Vec<String>,
    pub redundancy: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DecorCache {
    pub metadata: DecorCacheMetadata,
    pub pathways: BTreeMap<String, DecorPathwayScores>,
}

#[derive(Debug, Clone)]
pub struct DecorCacheExpectedMetadata {
    pub gmt_sha256: String,
    pub expression_sha256: Option<String>,
    pub correlation: DecorCorrelation,
    pub redundancy: DecorRedundancy,
    pub expression_gene_axis: String,
    pub expression_has_header: bool,
    pub gene_id_mode: String,
}

#[derive(Debug, Clone)]
pub struct DecorCacheCompatibility {
    pub reasons: Vec<String>,
}

impl DecorCacheCompatibility {
    pub fn is_compatible(&self) -> bool {
        self.reasons.is_empty()
    }
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open '{}'", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("Failed to read '{}'", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        write!(&mut hex, "{byte:02x}").expect("writing to a String cannot fail");
    }
    Ok(hex)
}

pub fn validate_decor_cache(
    cache_metadata: &DecorCacheMetadata,
    expected: &DecorCacheExpectedMetadata,
) -> DecorCacheCompatibility {
    let mut reasons = Vec::new();
    if cache_metadata.format != CACHE_FORMAT {
        reasons.push(format!(
            "cache format differs: cache={}",
            cache_metadata.format
        ));
    }
    if cache_metadata.version != CACHE_VERSION {
        reasons.push(format!(
            "cache format version is unsupported: cache={}",
            cache_metadata.version
        ));
    }
    if cache_metadata.gmt_sha256 != expected.gmt_sha256 {
        reasons.push("GMT SHA256 differs".to_string());
    }
    if let Some(expression_sha256) = &expected.expression_sha256
        && cache_metadata.expression_sha256 != *expression_sha256
    {
        reasons.push("expression SHA256 differs".to_string());
    }
    if cache_metadata.correlation != expected.correlation {
        reasons.push(format!(
            "correlation method differs: cache={}, requested={}",
            cache_metadata.correlation, expected.correlation
        ));
    }
    if cache_metadata.redundancy != expected.redundancy {
        reasons.push(format!(
            "redundancy mode differs: cache={}, requested={}",
            cache_metadata.redundancy, expected.redundancy
        ));
    }
    if cache_metadata.expression_gene_axis != expected.expression_gene_axis {
        reasons.push(format!(
            "expression gene axis differs: cache={}, requested={}",
            cache_metadata.expression_gene_axis, expected.expression_gene_axis
        ));
    }
    if cache_metadata.expression_has_header != expected.expression_has_header {
        reasons.push(format!(
            "expression header setting differs: cache={}, requested={}",
            cache_metadata.expression_has_header, expected.expression_has_header
        ));
    }
    if cache_metadata.gene_id_mode != expected.gene_id_mode {
        reasons.push(format!(
            "gene ID mode differs: cache={}, requested={}",
            cache_metadata.gene_id_mode, expected.gene_id_mode
        ));
    }
    DecorCacheCompatibility { reasons }
}

pub fn ensure_decor_cache_for_paths(
    pathways: &[Pathway],
    gmt_path: &Path,
    options: &DecorOptions,
    expression_has_header: bool,
) -> Result<(DecorCache, DecorCacheStatus)> {
    validate_decor_options(options)?;
    if options.correlation == DecorCorrelation::Spearman {
        bail!("spearman decor correlation is not implemented yet");
    }

    let cache_path = options
        .cache_path
        .as_deref()
        .context("method decor requires --decor-cache")?;
    let gmt_sha256 = file_sha256(gmt_path)?;
    let expression_sha256 = options
        .expression_path
        .as_deref()
        .map(file_sha256)
        .transpose()?;
    let expected = DecorCacheExpectedMetadata {
        gmt_sha256,
        expression_sha256: expression_sha256.clone(),
        correlation: options.correlation,
        redundancy: options.redundancy,
        expression_gene_axis: "rows".to_string(),
        expression_has_header,
        gene_id_mode: GENE_ID_MODE.to_string(),
    };

    // Cache identity is content-based: GMT, expression matrix, correlation, and
    // redundancy mode must match, while formula presets can change freely.
    let cache_exists = cache_path.exists();
    if cache_exists && options.cache_mode != DecorCacheMode::Rebuild {
        match read_decor_cache(cache_path) {
            Ok(cache) => {
                let compatibility = validate_decor_cache(&cache.metadata, &expected);
                if compatibility.is_compatible() {
                    return Ok((cache, DecorCacheStatus::Reused));
                }
                if options.cache_mode == DecorCacheMode::Reuse {
                    bail!("{}", incompatible_message(&compatibility, true));
                }
                if options.expression_path.is_none() {
                    bail!("{}", incompatible_message(&compatibility, false));
                }
            }
            Err(err) => {
                if options.cache_mode == DecorCacheMode::Reuse {
                    bail!("Decor cache could not be read: {err}");
                }
                if options.expression_path.is_none() {
                    bail!(
                        "Decor cache could not be read and --decor-expression was not provided: {err}"
                    );
                }
            }
        }
    } else if !cache_exists && options.cache_mode == DecorCacheMode::Reuse {
        bail!("decor cache does not exist: {}", cache_path.display());
    }

    let expression_path = options.expression_path.as_deref().context(
        "decor cache does not exist or is incompatible and --decor-expression was not provided",
    )?;
    let expression_sha256 = expression_sha256.context("internal error: missing expression hash")?;
    let cache = build_decor_cache_from_expression(
        pathways,
        expression_path,
        DecorCacheExpectedMetadata {
            expression_sha256: Some(expression_sha256),
            ..expected
        },
    )?;
    write_decor_cache_atomic(cache_path, &cache)?;
    let status = if cache_exists {
        DecorCacheStatus::Rebuilt
    } else {
        DecorCacheStatus::Built
    };
    Ok((cache, status))
}

pub(super) fn incompatible_message(
    compatibility: &DecorCacheCompatibility,
    suggest_rebuild: bool,
) -> String {
    let mut msg = String::from("Decor cache is incompatible:");
    for reason in &compatibility.reasons {
        msg.push_str("\n  - ");
        msg.push_str(reason);
    }
    if suggest_rebuild {
        msg.push_str("\nUse --decor-cache-mode rebuild with --decor-expression to rebuild it.");
    } else {
        msg.push_str(
            "\nProvide --decor-expression or use --decor-cache-mode rebuild to rebuild it.",
        );
    }
    msg
}

pub fn read_decor_cache(path: &Path) -> Result<DecorCache> {
    let file = File::open(path).with_context(|| format!("Failed to open '{}'", path.display()))?;
    let reader: Box<dyn BufRead> = if path.extension().is_some_and(|ext| ext == "gz") {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut metadata_map = BTreeMap::new();
    let mut pathways: BTreeMap<String, DecorPathwayScores> = BTreeMap::new();
    let mut saw_header = false;
    let mut row_count = 0usize;

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            let Some((key, value)) = comment.trim().split_once('=') else {
                continue;
            };
            metadata_map.insert(key.trim().to_string(), value.trim().to_string());
            continue;
        }
        if !saw_header {
            if line != "pathway\tgene\tredundancy" {
                bail!("decor cache is missing required pathway/gene/redundancy header");
            }
            saw_header = true;
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 3 {
            bail!(
                "Malformed decor cache line {}: expected pathway, gene, redundancy",
                line_idx + 1
            );
        }
        let redundancy: f32 = fields[2].parse().with_context(|| {
            format!(
                "Failed to parse redundancy '{}' on cache line {}",
                fields[2],
                line_idx + 1
            )
        })?;
        if !redundancy.is_finite() {
            bail!(
                "decor cache line {} has non-finite redundancy",
                line_idx + 1
            );
        }
        let entry = pathways
            .entry(fields[0].to_string())
            .or_insert_with(|| DecorPathwayScores {
                genes: Vec::new(),
                redundancy: Vec::new(),
            });
        entry.genes.push(fields[1].to_string());
        entry.redundancy.push(redundancy.clamp(0.0, 1.0));
        row_count += 1;
    }

    if !saw_header {
        bail!("decor cache is missing tabular header");
    }
    let metadata = parse_cache_metadata(&metadata_map)?;
    if metadata.n_rows != row_count {
        bail!(
            "decor cache row count metadata mismatch: metadata={}, observed={}",
            metadata.n_rows,
            row_count
        );
    }
    Ok(DecorCache { metadata, pathways })
}

pub(super) fn required_meta<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    map.get(key)
        .map(String::as_str)
        .with_context(|| format!("decor cache is missing metadata key: {key}"))
}

pub(super) fn parse_meta<T: Keyword>(map: &BTreeMap<String, String>, key: &str) -> Result<T> {
    let value = required_meta(map, key)?;
    T::from_name(value)
        .with_context(|| format!("unsupported decor {key} in cache metadata: {value}"))
}

pub(super) fn parse_cache_metadata(map: &BTreeMap<String, String>) -> Result<DecorCacheMetadata> {
    Ok(DecorCacheMetadata {
        format: required_meta(map, "rsfgsea_decor_cache_format")?.to_string(),
        version: required_meta(map, "rsfgsea_decor_cache_version")?.to_string(),
        created_by: required_meta(map, "created_by")?.to_string(),
        gmt_sha256: required_meta(map, "gmt_sha256")?.to_string(),
        expression_sha256: required_meta(map, "expression_sha256")?.to_string(),
        correlation: parse_meta(map, "correlation")?,
        redundancy: parse_meta(map, "redundancy")?,
        expression_gene_axis: required_meta(map, "expression_gene_axis")?.to_string(),
        expression_has_header: required_meta(map, "expression_has_header")?.parse()?,
        gene_id_mode: required_meta(map, "gene_id_mode")?.to_string(),
        n_pathways: required_meta(map, "n_pathways")?.parse()?,
        n_rows: required_meta(map, "n_rows")?.parse()?,
    })
}

pub fn write_decor_cache_atomic(path: &Path, cache: &DecorCache) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create cache directory '{}'", parent.display()))?;
    }
    let pid = std::process::id();
    let tmp_path = tmp_cache_path(path, pid);
    let result = (|| -> Result<()> {
        let file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create '{}'", tmp_path.display()))?;
        if path.extension().is_some_and(|ext| ext == "gz") {
            let mut writer = GzEncoder::new(file, Compression::default());
            write_cache_contents(&mut writer, cache)?;
            writer.finish()?.sync_all()?;
        } else {
            let mut writer = BufWriter::new(file);
            write_cache_contents(&mut writer, cache)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
        }
        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "Failed to rename temporary cache '{}' to '{}'",
                tmp_path.display(),
                path.display()
            )
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

pub(super) fn tmp_cache_path(path: &Path, pid: u32) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("decor-cache");
    path.with_file_name(format!("{file_name}.tmp.{pid}"))
}

pub(super) fn write_cache_contents<W: Write>(writer: &mut W, cache: &DecorCache) -> Result<()> {
    let md = &cache.metadata;
    writeln!(writer, "# rsfgsea_decor_cache_format={}", md.format)?;
    writeln!(writer, "# rsfgsea_decor_cache_version={}", md.version)?;
    writeln!(writer, "# created_by={}", md.created_by)?;
    writeln!(writer, "# gmt_sha256={}", md.gmt_sha256)?;
    writeln!(writer, "# expression_sha256={}", md.expression_sha256)?;
    writeln!(writer, "# correlation={}", md.correlation)?;
    writeln!(writer, "# redundancy={}", md.redundancy)?;
    writeln!(writer, "# expression_gene_axis={}", md.expression_gene_axis)?;
    writeln!(
        writer,
        "# expression_has_header={}",
        md.expression_has_header
    )?;
    writeln!(writer, "# gene_id_mode={}", md.gene_id_mode)?;
    writeln!(writer, "# n_pathways={}", md.n_pathways)?;
    writeln!(writer, "# n_rows={}", md.n_rows)?;
    writeln!(writer, "pathway\tgene\tredundancy")?;
    for (pathway, scores) in &cache.pathways {
        for (gene, redundancy) in scores.genes.iter().zip(scores.redundancy.iter()) {
            writeln!(writer, "{pathway}\t{gene}\t{redundancy:.8}")?;
        }
    }
    Ok(())
}
