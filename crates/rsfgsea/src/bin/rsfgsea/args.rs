use crate::common::keyword;
use anyhow::{Result, bail};
use clap::{Parser, ValueEnum};
use rsfgsea::prelude::*;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    /// Path to the ranked list file (TSV/whitespace: gene, score)
    #[arg(short, long)]
    pub ranks: PathBuf,

    /// Path to the GMT file
    #[arg(short, long)]
    pub gmt: PathBuf,

    /// Simple-stage permutations, or null permutations per Blitz calibration anchor
    #[arg(short = 'n', long = "nPermSimple", default_value_t = 1000)]
    pub n_perm_simple: usize,

    /// Run simple mode with this many permutations in fgsea wrapper mode. P-values then cannot be
    /// smaller than about 1/(nperm + 1)
    #[arg(long = "nperm")]
    pub nperm: Option<usize>,

    /// Random seed. Omit for a fresh non-Blitz seed; Blitz defaults to deterministic seed 0.
    #[arg(short, long)]
    pub seed: Option<u64>,

    /// Output TSV path
    #[arg(short, long)]
    pub output: PathBuf,

    /// Minimal size of a gene set to test (defaults to 1, or 5 in blitz mode)
    #[arg(long = "minSize", visible_alias = "min-size")]
    pub min_size: Option<usize>,

    /// Maximal gene-set size (defaults to ranks length - 1, or 4000 in Blitz mode)
    #[arg(long = "maxSize")]
    pub max_size: Option<usize>,

    /// Eps parameter for multilevel GSEA
    #[arg(long, default_value_t = 1e-50)]
    pub eps: f64,

    /// Multilevel sample size (R fgsea's sampleSize)
    #[arg(
        long = "sampleSize",
        visible_alias = "sample-size",
        default_value_t = 101
    )]
    pub sample_size: usize,

    /// Decor lower-tail reliability mode for multilevel runs
    #[arg(
        long = "decor-tail-reliability",
        value_enum,
        default_value_t = DecorTailReliabilityArg::Off
    )]
    pub decor_tail_reliability: DecorTailReliabilityArg,

    /// Adaptive decor tail trigger p-value threshold
    #[arg(
        long = "decor-tail-pvalue-threshold",
        default_value_t = 1e-4,
        hide = true
    )]
    pub decor_tail_pvalue_threshold: f64,

    /// Adaptive decor tail trigger log2err threshold
    #[arg(
        long = "decor-tail-log2err-threshold",
        default_value_t = 0.75,
        hide = true
    )]
    pub decor_tail_log2err_threshold: f64,

    /// First adaptive decor tail sample size
    #[arg(
        long = "decor-tail-first-sampleSize",
        visible_alias = "decor-tail-first-sample-size",
        default_value_t = 401,
        hide = true
    )]
    pub decor_tail_first_sample_size: usize,

    /// First adaptive decor tail seed count
    #[arg(long = "decor-tail-first-seeds", default_value_t = 3, hide = true)]
    pub decor_tail_first_seeds: usize,

    /// Final adaptive decor tail sample size for unstable first-tier estimates
    #[arg(
        long = "decor-tail-final-sampleSize",
        visible_alias = "decor-tail-final-sample-size",
        default_value_t = 801,
        hide = true
    )]
    pub decor_tail_final_sample_size: usize,

    /// Final adaptive decor tail seed count for unstable first-tier estimates
    #[arg(long = "decor-tail-final-seeds", default_value_t = 5, hide = true)]
    pub decor_tail_final_seeds: usize,

    /// Escalate adaptive decor tail estimates when first-tier -log10(p) range exceeds this value
    #[arg(
        long = "decor-tail-max-log10-range",
        default_value_t = 0.25,
        hide = true
    )]
    pub decor_tail_max_log10_range: f64,

    /// Score type (std, pos, neg)
    #[arg(
        long = "scoreType",
        visible_alias = "score-type",
        value_parser = keyword::<ScoreType>(),
        default_value_t = ScoreType::Std
    )]
    pub score_type: ScoreType,

    /// GSEA parameter value
    #[arg(
        long = "gseaParam",
        visible_alias = "gsea-param",
        default_value_t = 1.0
    )]
    pub gsea_param: f64,

    /// Execution mode: fgsea (simple stage, then multilevel refinement), multilevel, simple (fixed
    /// permutations only), or blitz
    #[arg(long, value_parser = keyword::<InterfaceMode>(), default_value_t = InterfaceMode::Fgsea)]
    pub mode: InterfaceMode,

    /// Number of blitz calibration anchors
    #[arg(long = "blitz-anchors", default_value_t = 40)]
    pub blitz_anchors: usize,

    /// Force symmetric positive/negative blitz null fits
    #[arg(long = "blitz-symmetric")]
    pub blitz_symmetric: bool,

    /// Disable blitz signature centering
    #[arg(long = "blitz-no-center")]
    pub blitz_no_center: bool,

    /// Enable blitz in-process signature model cache for repeated embedded calls
    #[arg(long = "blitz-signature-cache")]
    pub blitz_signature_cache: bool,

    /// Upstream-compatible Blitz normal-tail setting; currently interface-only
    #[arg(long = "blitz-accuracy", default_value_t = 40)]
    pub blitz_accuracy: usize,

    /// Decimal precision for the high-precision fallback used by extreme Blitz tails
    #[arg(long = "blitz-deep-accuracy", default_value_t = 50)]
    pub blitz_deep_accuracy: usize,

    /// Enrichment method: classic fgsea-compatible statistics or decor
    #[arg(long, value_parser = keyword::<EnrichmentMethod>(), default_value_t = EnrichmentMethod::Classic)]
    pub method: EnrichmentMethod,

    /// Path to the decor redundancy cache
    #[arg(long = "decor-cache")]
    pub decor_cache: Option<PathBuf>,

    /// Path to a normalized expression matrix used to build the decor cache
    #[arg(long = "decor-expression")]
    pub decor_expression: Option<PathBuf>,

    /// Decor preset: sensitive, balanced, specific, or strict. Defaults to balanced.
    #[arg(long = "decor-preset", value_parser = keyword::<DecorPreset>())]
    pub decor_preset: Option<DecorPreset>,

    /// Easy decor stringency control from 0 to 100; autoswitches calibrated presets.
    #[arg(long = "decor-stringency")]
    pub decor_stringency: Option<f64>,

    /// Override decor redundancy penalty strength
    #[arg(long = "decor-alpha", hide = true)]
    pub decor_alpha: Option<f64>,

    /// Decor cache handling mode
    #[arg(long = "decor-cache-mode", value_parser = keyword::<DecorCacheMode>(), default_value_t = DecorCacheMode::Auto)]
    pub decor_cache_mode: DecorCacheMode,

    /// Decor expression correlation method
    #[arg(
        long = "decor-correlation",
        value_parser = keyword::<DecorCorrelation>(),
        default_value_t = DecorCorrelation::Pearson,
        hide = true
    )]
    pub decor_correlation: DecorCorrelation,

    /// Decor redundancy score definition
    #[arg(
        long = "decor-redundancy",
        value_parser = keyword::<DecorRedundancy>(),
        default_value = "positive-mean",
        hide = true
    )]
    pub decor_redundancy: DecorRedundancy,

    /// Override decor hit-weight formula
    #[arg(long = "decor-weight-formula", value_parser = keyword::<DecorWeightFormula>(), hide = true)]
    pub decor_weight_formula: Option<DecorWeightFormula>,

    /// Override threshold tau for threshold-rational decor weights
    #[arg(long = "decor-threshold", hide = true)]
    pub decor_threshold: Option<f64>,

    /// Small positive epsilon for scaled decor formulas
    #[arg(long = "decor-scale-epsilon", default_value_t = 1e-12, hide = true)]
    pub decor_scale_epsilon: f64,

    /// Decor expression matrix format
    #[arg(long = "decor-expression-format", value_enum, default_value_t = DecorExpressionFormatArg::Auto)]
    pub decor_expression_format: DecorExpressionFormatArg,

    /// Whether the decor expression matrix has a header row
    #[arg(long = "decor-expression-has-header", default_value_t = true)]
    pub decor_expression_has_header: bool,

    /// Workers (0 = default Rayon behavior, or 4 Blitz calibration workers)
    #[arg(long, default_value_t = 0)]
    pub nproc: usize,

    /// Enable GPU (requires gpu feature)
    #[arg(long)]
    pub gpu: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum DecorTailReliabilityArg {
    Off,
    Adaptive,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum DecorExpressionFormatArg {
    Auto,
    Tsv,
    Csv,
}

impl Args {
    /// Turn the arguments into a checked request, plus how decor was tuned.
    pub fn to_request(&self, seed: u64) -> Result<(GseaRequest, DecorTuning)> {
        let frontend = Frontend::Cli;
        if self.decor_expression_format == DecorExpressionFormatArg::Csv {
            bail!("CSV decor expression format is not implemented yet; use tab-separated input.");
        }
        let (decor, tuning) = self.decor_options()?;
        let request = GseaRequest {
            mode: self.mode,
            method: self.method,
            gpu: self.gpu,
            nproc: self.nproc,
            n_perm_simple: self.n_perm_simple,
            nperm: self.nperm,
            seed: Some(seed),
            min_size: self.min_size,
            max_size: self.max_size,
            eps: self.eps,
            score_type: self.score_type,
            gsea_param: self.gsea_param,
            sample_size: self.sample_size,
            sample_kind: RSampleKind::Rejection,
            decor,
            decor_tail: self.decor_tail()?,
            blitz: BlitzOptions {
                anchors: self.blitz_anchors,
                symmetric: self.blitz_symmetric,
                center: !self.blitz_no_center,
                accuracy: self.blitz_accuracy,
                deep_accuracy: self.blitz_deep_accuracy,
                signature_cache: self.blitz_signature_cache,
                ..BlitzOptions::default()
            },
        };
        request.validate(frontend)?;
        Ok((request, tuning))
    }

    fn decor_options(&self) -> Result<(DecorOptions, DecorTuning)> {
        let mut options = DecorOptions {
            cache_path: self.decor_cache.clone(),
            expression_path: self.decor_expression.clone(),
            expression_has_header: self.decor_expression_has_header,
            cache_mode: self.decor_cache_mode,
            correlation: self.decor_correlation,
            redundancy: self.decor_redundancy,
            scale_epsilon: self.decor_scale_epsilon,
            ..DecorOptions::default()
        };
        let tuning = apply_decor_tuning(
            &mut options,
            self.decor_preset,
            self.decor_stringency,
            Frontend::Cli,
        )
        .map_err(anyhow::Error::msg)?;
        if let Some(formula) = self.decor_weight_formula {
            options.weight_formula = formula;
        }
        if let Some(alpha) = self.decor_alpha {
            options.alpha = alpha;
        }
        if let Some(threshold) = self.decor_threshold {
            options.threshold_tau = threshold;
        }
        Ok((options, tuning))
    }

    fn decor_tail(&self) -> Result<Option<DecorTailReliabilityOptions>> {
        if self.decor_tail_reliability == DecorTailReliabilityArg::Off {
            return Ok(None);
        }
        if self.method != EnrichmentMethod::Decor {
            bail!("--decor-tail-reliability applies only to --method decor.");
        }
        for (name, value) in [
            ("pvalue-threshold", self.decor_tail_pvalue_threshold),
            ("log2err-threshold", self.decor_tail_log2err_threshold),
            ("max-log10-range", self.decor_tail_max_log10_range),
        ] {
            if value <= 0.0 || !value.is_finite() {
                bail!("--decor-tail-{name} must be finite and > 0.");
            }
        }
        if self.decor_tail_first_sample_size == 0 || self.decor_tail_final_sample_size == 0 {
            bail!("adaptive decor tail sample sizes must be greater than 0.");
        }
        if self.decor_tail_first_seeds == 0 || self.decor_tail_final_seeds == 0 {
            bail!("adaptive decor tail seed counts must be greater than 0.");
        }
        Ok(Some(DecorTailReliabilityOptions {
            pvalue_threshold: self.decor_tail_pvalue_threshold,
            log2err_threshold: self.decor_tail_log2err_threshold,
            first_sample_size: self.decor_tail_first_sample_size,
            first_seeds: self.decor_tail_first_seeds,
            final_sample_size: self.decor_tail_final_sample_size,
            final_seeds: self.decor_tail_final_seeds,
            max_log10_range: self.decor_tail_max_log10_range,
        }))
    }
}
