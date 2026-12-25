use crate::core::ScoreType;
use crate::rng_compat::RSampleKind;

/// Settings shared by the fgsea-compatible, GPU and decor runs.
///
/// ```
/// use rsfgsea::prelude::*;
///
/// let options = FgseaOptions {
///     seed: Some(42),
///     min_size: 15,
///     max_size: 500,
///     ..FgseaOptions::default()
/// };
/// assert!(options.multilevel);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FgseaOptions {
    /// Permutations in the simple stage.
    pub n_perm: usize,
    /// Refine small p-values with the multilevel algorithm. On by default.
    ///
    /// Off gives fgseaSimple. It counts `n_perm` random sets, so it cannot
    /// return a p-value below about `1 / (n_perm + 1)`, however strong the
    /// enrichment is. Turning this on or off changes p-values that were
    /// published with the other setting.
    pub multilevel: bool,
    /// Random seed. `None` draws a fresh one.
    pub seed: Option<u64>,
    /// Smallest pathway size to test, counted after matching to the ranked genes.
    pub min_size: usize,
    /// Largest pathway size to test. Always capped at one less than the gene count.
    pub max_size: usize,
    /// Lower bound for multilevel p-values.
    pub eps: f64,
    pub score_type: ScoreType,
    pub gsea_param: f64,
    /// Multilevel sample size.
    pub sample_size: usize,
    /// R `sample.kind` to reproduce.
    pub sample_kind: RSampleKind,
}

impl Default for FgseaOptions {
    fn default() -> Self {
        Self {
            n_perm: 1000,
            multilevel: true,
            seed: None,
            min_size: 1,
            max_size: usize::MAX,
            eps: 1e-50,
            score_type: ScoreType::Std,
            gsea_param: 1.0,
            sample_size: 101,
            sample_kind: RSampleKind::Rejection,
        }
    }
}
