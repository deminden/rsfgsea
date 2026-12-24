//! Build redundancy scores from an expression matrix.

use super::cache::{
    CACHE_FORMAT, CACHE_VERSION, DecorCache, DecorCacheExpectedMetadata, DecorCacheMetadata,
    DecorPathwayScores,
};
use crate::core::{DecorCorrelation, DecorRedundancy, Pathway};
use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug)]
pub(super) struct ExpressionMatrix {
    pub(super) genes: Vec<String>,
    pub(super) values: Vec<Vec<f64>>,
}

pub(super) fn read_expression_matrix(path: &Path, has_header: bool) -> Result<ExpressionMatrix> {
    let file = File::open(path).with_context(|| format!("Failed to open '{}'", path.display()))?;
    let reader: Box<dyn BufRead> = if path.extension().is_some_and(|ext| ext == "gz") {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut genes = Vec::new();
    let mut values = Vec::new();
    let mut seen = HashSet::new();
    let mut expected_cols = None;

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if has_header && line_idx == 0 {
            let cols = line.split('\t').count();
            if cols < 3 {
                bail!("expression matrix header must contain gene and at least two sample columns");
            }
            expected_cols = Some(cols - 1);
            continue;
        }

        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 3 {
            bail!(
                "Malformed expression matrix line {}: expected gene and at least two sample columns",
                line_idx + 1
            );
        }
        if let Some(cols) = expected_cols {
            if fields.len() - 1 != cols {
                bail!(
                    "Malformed expression matrix line {}: expected {} sample columns, found {}",
                    line_idx + 1,
                    cols,
                    fields.len() - 1
                );
            }
        } else {
            expected_cols = Some(fields.len() - 1);
        }

        let gene = fields[0].to_string();
        if gene.is_empty() {
            bail!(
                "expression matrix line {} has an empty gene identifier",
                line_idx + 1
            );
        }
        if !seen.insert(gene.clone()) {
            bail!("expression matrix has duplicate gene identifier: {gene}");
        }
        let row: Vec<f64> = fields[1..]
            .iter()
            .map(|value| {
                value.parse::<f64>().with_context(|| {
                    format!(
                        "Failed to parse expression value '{}' on line {}",
                        value,
                        line_idx + 1
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if row.iter().any(|value| !value.is_finite()) {
            bail!(
                "expression matrix line {} contains a non-finite value",
                line_idx + 1
            );
        }
        genes.push(gene);
        values.push(row);
    }

    if values.is_empty() {
        bail!("expression matrix contains no gene rows");
    }
    if expected_cols.unwrap_or(0) < 2 {
        bail!("expression matrix must contain at least two sample columns");
    }
    Ok(ExpressionMatrix { genes, values })
}

pub(super) fn standardized_rows(matrix: ExpressionMatrix) -> HashMap<String, Vec<f64>> {
    matrix
        .genes
        .into_iter()
        .zip(matrix.values)
        .map(|(gene, values)| {
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let centered: Vec<f64> = values.iter().map(|value| value - mean).collect();
            let ss = centered.iter().map(|value| value * value).sum::<f64>();
            if ss <= 0.0 {
                (gene, vec![0.0; centered.len()])
            } else {
                let scale = ss.sqrt();
                (
                    gene,
                    centered.into_iter().map(|value| value / scale).collect(),
                )
            }
        })
        .collect()
}

pub fn build_decor_cache_from_expression(
    pathways: &[Pathway],
    expression_path: &Path,
    expected: DecorCacheExpectedMetadata,
) -> Result<DecorCache> {
    if expected.correlation == DecorCorrelation::Spearman {
        bail!("spearman decor correlation is not implemented yet");
    }
    let expression = read_expression_matrix(expression_path, expected.expression_has_header)?;
    let standardized = standardized_rows(expression);

    // Store per-gene redundancy in pathway order so later runs only need ranks
    // and the cache; expression is not re-read when the cache is compatible.
    let mut rows: Vec<(String, DecorPathwayScores)> = pathways
        .par_iter()
        .map(|pathway| {
            let mut genes = Vec::new();
            let mut vectors = Vec::new();
            let mut seen = HashSet::new();
            for gene in &pathway.genes {
                if !seen.insert(gene) {
                    continue;
                }
                if let Some(vector) = standardized.get(gene) {
                    genes.push(gene.clone());
                    vectors.push(vector.as_slice());
                }
            }
            let redundancy = compute_redundancy(&vectors, expected.redundancy);
            (
                pathway.name.clone(),
                DecorPathwayScores { genes, redundancy },
            )
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));

    let n_rows = rows.iter().map(|(_, row)| row.genes.len()).sum();
    let metadata = DecorCacheMetadata {
        format: CACHE_FORMAT.to_string(),
        version: CACHE_VERSION.to_string(),
        created_by: "rsfgsea".to_string(),
        gmt_sha256: expected.gmt_sha256,
        expression_sha256: expected
            .expression_sha256
            .unwrap_or_else(|| "unknown".to_string()),
        correlation: expected.correlation,
        redundancy: expected.redundancy,
        expression_gene_axis: expected.expression_gene_axis,
        expression_has_header: expected.expression_has_header,
        gene_id_mode: expected.gene_id_mode,
        n_pathways: rows.len(),
        n_rows,
    };
    Ok(DecorCache {
        metadata,
        pathways: rows.into_iter().collect(),
    })
}

pub(super) fn compute_redundancy(vectors: &[&[f64]], mode: DecorRedundancy) -> Vec<f32> {
    let m = vectors.len();
    if m < 2 {
        return vec![0.0; m];
    }
    let mut sums = vec![0.0_f64; m];
    for i in 0..m {
        for j in i + 1..m {
            let corr = vectors[i]
                .iter()
                .zip(vectors[j].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .clamp(-1.0, 1.0);
            let value = match mode {
                DecorRedundancy::PositiveMean => corr.max(0.0),
                DecorRedundancy::AbsMean => corr.abs(),
            };
            sums[i] += value;
            sums[j] += value;
        }
    }
    let denom = (m - 1) as f64;
    sums.into_iter()
        .map(|sum| (sum / denom).clamp(0.0, 1.0) as f32)
        .collect()
}
