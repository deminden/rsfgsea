//! Entry points for the Criterion benchmarks. Not a public API.

use super::model::{BlitzModelParams, estimate_anchor_fits, estimate_model, model_params_by_size};
use super::signature::{BlitzSignature, CleanedPathway, clean_pathways, prepare_signature};
use super::tail::gamma_tail_probability_with_fallback_flag;
use super::{mpmath, score_blitz_pathways, validate_options};
use crate::core::{BlitzOptions, Pathway, RankedList};
use anyhow::Result;

#[doc(hidden)]
pub struct BlitzBenchPrepared {
    pub(super) signature: BlitzSignature,
    pub(super) cleaned: Vec<CleanedPathway>,
    pub(super) params_by_size: Vec<Option<BlitzModelParams>>,
    pub(super) options: BlitzOptions,
}

#[doc(hidden)]
pub fn __bench_blitz_prepare_scoring(
    ranks: &RankedList,
    pathways: &[Pathway],
    options: &BlitzOptions,
) -> Result<BlitzBenchPrepared> {
    validate_options(options, ranks.len())?;
    let signature = prepare_signature(ranks, options.center);
    let cleaned = clean_pathways(pathways, &signature);
    let model = estimate_model(&signature, &cleaned, options)?;
    let params_by_size = model_params_by_size(&model, &cleaned, options);
    Ok(BlitzBenchPrepared {
        signature,
        cleaned,
        params_by_size,
        options: options.clone(),
    })
}

#[doc(hidden)]
pub fn __bench_blitz_anchor_calibration(
    ranks: &RankedList,
    pathways: &[Pathway],
    options: &BlitzOptions,
) -> Result<usize> {
    validate_options(options, ranks.len())?;
    let signature = prepare_signature(ranks, options.center);
    let cleaned = clean_pathways(pathways, &signature);
    let (_, fits) = estimate_anchor_fits(&signature, &cleaned, options)?;
    Ok(fits.len())
}

#[doc(hidden)]
pub fn __bench_blitz_score_prepared(prepared: &BlitzBenchPrepared) -> Result<usize> {
    let scored = score_blitz_pathways(
        &prepared.signature,
        &prepared.cleaned,
        &prepared.params_by_size,
        &prepared.options,
    )?;
    Ok(scored.len())
}

#[doc(hidden)]
pub fn __bench_blitz_tail_microcases(deep_accuracy: usize) -> Result<f64> {
    let cases = [
        (mpmath::TailBranch::Positive, 0.73, 2.8, 0.19, 0.57),
        (mpmath::TailBranch::Negative, 1.19, 4.2, 0.31, 0.44),
        (mpmath::TailBranch::Positive, 13.0, 1.4, 0.18, 0.63),
        (mpmath::TailBranch::Negative, 1.0e-12, 3.5, 0.42, 0.51),
    ];
    let mut sum = 0.0;
    for (branch, x, alpha, beta, pos_ratio) in cases {
        let (tail, _) = gamma_tail_probability_with_fallback_flag(
            branch,
            x,
            alpha,
            beta,
            pos_ratio,
            deep_accuracy,
        )?;
        sum += tail.p_value + tail.prob_two_tailed + tail.gamma_prob;
    }
    Ok(sum)
}
