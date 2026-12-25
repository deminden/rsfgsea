//! Blitz-compatible GSEA: gamma null fits calibrated on anchor set sizes.

mod bench;
mod compat;
mod enrichment;
mod gamma;
mod gamma_fit;
mod model;
mod mpmath;
mod signature;
mod smoothing;
mod tail;

use crate::algo_support::cmp_numbers;
use crate::core::{BlitzOptions, EnrichmentResult, Pathway, RankedList};
use anyhow::{Result, bail};
use enrichment::{BlitzScoreScratch, enrichment_score_for_indices, leading_edge_blitz};
use model::{BlitzModelParams, estimate_model_with_cache, model_params_by_size};
use rayon::prelude::*;
use signature::{BlitzSignature, CleanedPathway, clean_pathways, prepare_signature};
use std::time::Instant;
use tail::{gamma_tail_probability_with_fallback_flag, normal_isf};

pub use bench::{
    __bench_blitz_anchor_calibration, __bench_blitz_prepare_scoring, __bench_blitz_score_prepared,
    __bench_blitz_tail_microcases, BlitzBenchPrepared,
};

struct ScoredBlitzPathway {
    result: EnrichmentResult,
    cdf_calls: usize,
    fallback_calls: usize,
}

struct BlitzTimingLogger {
    enabled: bool,
}

impl BlitzTimingLogger {
    fn new() -> Self {
        Self {
            enabled: std::env::var_os("RSFGSEA_BLITZ_TIMINGS").is_some(),
        }
    }

    fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    fn finish(&self, stage: &str, start: Option<Instant>) {
        if let Some(start) = start {
            eprintln!(
                "RSFGSEA_BLITZ_TIMING\t{stage}\t{:.6}",
                start.elapsed().as_secs_f64()
            );
        }
    }

    fn value(&self, stage: &str, value: usize) {
        if self.enabled {
            eprintln!("RSFGSEA_BLITZ_TIMING\t{stage}\t{value}");
        }
    }
}

pub fn fgsea_blitz_with_options(
    ranks: &RankedList,
    pathways: &[Pathway],
    options: &BlitzOptions,
) -> Result<Vec<EnrichmentResult>> {
    validate_options(options, ranks.len())?;
    ranks.check(1.0).map_err(anyhow::Error::msg)?;

    let timings = BlitzTimingLogger::new();
    let stage = timings.start();
    let signature = prepare_signature(ranks, options.center);
    timings.finish("prepare_signature", stage);

    let stage = timings.start();
    let cleaned = clean_pathways(pathways, &signature);
    timings.finish("clean_pathways", stage);
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }

    // Calibrate one library-level null model, then score each pathway with the
    // interpolated parameters for its observed size.
    let stage = timings.start();
    let (model, model_cache_hit) = estimate_model_with_cache(&signature, &cleaned, options)?;
    timings.finish("estimate_model", stage);
    timings.value("model_cache_hit", usize::from(model_cache_hit));

    let stage = timings.start();
    let params_by_size = model_params_by_size(&model, &cleaned, options);
    timings.finish("model_param_cache", stage);

    let stage = timings.start();
    let scored = score_blitz_pathways(&signature, &cleaned, &params_by_size, options)?;
    timings.finish("final_es_leading_edge_gamma", stage);
    timings.value(
        "gamma_cdf_calls",
        scored.iter().map(|row| row.cdf_calls).sum::<usize>(),
    );
    timings.value(
        "gamma_fallback_calls",
        scored.iter().map(|row| row.fallback_calls).sum::<usize>(),
    );

    let mut results = scored.into_iter().map(|row| row.result).collect::<Vec<_>>();

    let stage = timings.start();
    apply_statsmodels_bh_adjustment(&mut results);
    results.sort_by(|a, b| {
        cmp_numbers(a.p_value, b.p_value).then_with(|| a.pathway_name.cmp(&b.pathway_name))
    });
    timings.finish("bh_and_sort", stage);
    Ok(results)
}

fn score_blitz_pathways(
    signature: &BlitzSignature,
    cleaned: &[CleanedPathway],
    params_by_size: &[Option<BlitzModelParams>],
    options: &BlitzOptions,
) -> Result<Vec<ScoredBlitzPathway>> {
    let jobs = cleaned
        .iter()
        .filter_map(|pathway| {
            let size = pathway.genes.len();
            if size < options.min_size || size > options.max_size {
                return None;
            }
            let params = params_by_size
                .get(size)
                .and_then(|params| *params)
                .expect("model parameters should be cached for every kept size");
            Some((pathway, params))
        })
        .collect::<Vec<_>>();
    let processes = options.processes.max(1);
    let score = |scratch: &mut BlitzScoreScratch,
                 (pathway, params): &(&CleanedPathway, BlitzModelParams)|
     -> Result<ScoredBlitzPathway> {
        score_cleaned_pathway(signature, pathway, *params, options.deep_accuracy, scratch)
    };

    if processes == 1 {
        let mut scratch = BlitzScoreScratch::new(signature.abs_scores.len());
        let mut out = Vec::with_capacity(jobs.len());
        for job in &jobs {
            out.push(score(&mut scratch, job)?);
        }
        return Ok(out);
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(processes)
        .build()?;
    pool.install(|| {
        let min_len = 128.min(jobs.len().max(1));
        jobs.par_iter()
            .with_min_len(min_len)
            .map_init(
                || BlitzScoreScratch::new(signature.abs_scores.len()),
                |scratch, job| score(scratch, job),
            )
            .collect::<Result<Vec<_>>>()
    })
}

fn score_cleaned_pathway(
    signature: &BlitzSignature,
    pathway: &CleanedPathway,
    params: BlitzModelParams,
    deep_accuracy: usize,
    scratch: &mut BlitzScoreScratch,
) -> Result<ScoredBlitzPathway> {
    let extrema = enrichment_score_for_indices(
        &signature.abs_scores,
        &pathway.hit_indices,
        &pathway.sorted_hit_indices,
        scratch,
    );
    let leading_edge = leading_edge_blitz(
        signature,
        &pathway.leading_hits,
        extrema.rmax,
        extrema.max_value,
        extrema.rmin,
        extrema.min_value,
        extrema.peak_idx,
        scratch,
    );
    let es = extrema.es;
    let (p_value, nes, fallback_used) = if es > 0.0 {
        let (tail, fallback_used) = gamma_tail_probability_with_fallback_flag(
            mpmath::TailBranch::Positive,
            es,
            params.pos_alpha,
            params.pos_beta,
            params.pos_ratio,
            deep_accuracy,
        )?;
        let nes = normal_isf(tail.prob_two_tailed);
        (tail.p_value, Some(nes), fallback_used)
    } else {
        let (tail, fallback_used) = gamma_tail_probability_with_fallback_flag(
            mpmath::TailBranch::Negative,
            -es,
            params.neg_alpha,
            params.neg_beta,
            params.pos_ratio,
            deep_accuracy,
        )?;
        let mut nes = -normal_isf(tail.prob_two_tailed);
        if nes == 0.0 {
            nes = -0.0;
        }
        (tail.p_value, Some(nes), fallback_used)
    };

    Ok(ScoredBlitzPathway {
        result: EnrichmentResult {
            pathway_name: pathway.name.clone(),
            size: pathway.genes.len(),
            es,
            nes,
            p_value,
            padj: None,
            log2err: None,
            leading_edge,
        },
        cdf_calls: 1,
        fallback_calls: usize::from(fallback_used),
    })
}

fn validate_options(options: &BlitzOptions, n_genes: usize) -> Result<()> {
    if n_genes == 0 {
        bail!("blitz mode requires at least one ranked gene.");
    }
    if options.permutations == 0 {
        bail!("blitz permutations must be greater than 0.");
    }
    if options.anchors == 0 {
        bail!("blitz anchors must be greater than 0.");
    }
    if options.min_size == 0 {
        bail!("blitz minSize must be greater than 0.");
    }
    if options.max_size == 0 {
        bail!("blitz maxSize must be greater than 0.");
    }
    if options.processes == 0 {
        bail!("blitz processes must be greater than 0.");
    }
    Ok(())
}

fn apply_statsmodels_bh_adjustment(results: &mut [EnrichmentResult]) {
    if results.is_empty() {
        return;
    }
    let mut indices = (0..results.len())
        .filter(|&idx| results[idx].p_value.is_finite())
        .collect::<Vec<_>>();
    indices.sort_by(|&a, &b| cmp_numbers(results[a].p_value, results[b].p_value));
    let m = indices.len() as f64;
    let mut prev = 1.0;
    for rank_idx in (0..indices.len()).rev() {
        let idx = indices[rank_idx];
        let ecdf = (rank_idx + 1) as f64 / m;
        let corrected = (results[idx].p_value / ecdf).min(prev).min(1.0);
        results[idx].padj = Some(corrected);
        prev = corrected;
    }
}

#[cfg(test)]
mod tests;
