//! Null model: anchor permutations, gamma fits and smoothing.

use super::compat::NumpyMt19937;
use super::enrichment::{enrichment_score_for_hits, enrichment_score_for_hits_u32};
use super::gamma_fit::{GammaFitScratch, fit_gamma_floc0_with_scratch};
use super::signature::{BlitzSignature, CleanedPathway, max_cleaned_library_size};
use super::smoothing::{LinearInterp, lowess_interpolation};
use crate::core::BlitzOptions;
use anyhow::{Result, bail};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

#[derive(Debug, Clone)]
pub(super) struct AnchorFit {
    pub(super) alpha_pos: f64,
    pub(super) beta_pos: f64,
    pub(super) alpha_neg: f64,
    pub(super) beta_neg: f64,
    pub(super) pos_ratio: f64,
}

#[derive(Clone)]
pub(super) struct BlitzModel {
    pub(super) alpha_pos: LinearInterp,
    pub(super) beta_pos: LinearInterp,
    pub(super) pos_ratio: LinearInterp,
    pub(super) alpha_neg: LinearInterp,
    pub(super) beta_neg: LinearInterp,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct BlitzModelCacheKey {
    pub(super) signature_digest: [u8; 32],
    pub(super) signature_len: usize,
    pub(super) max_library_size: usize,
    pub(super) permutations: usize,
    pub(super) anchors: usize,
    pub(super) processes: usize,
    pub(super) symmetric: bool,
    pub(super) seed: u64,
    pub(super) center: bool,
}

pub(super) static BLITZ_MODEL_CACHE: OnceLock<RwLock<HashMap<BlitzModelCacheKey, BlitzModel>>> =
    OnceLock::new();

#[derive(Clone, Copy)]
pub(super) struct BlitzModelParams {
    pub(super) pos_alpha: f64,
    pub(super) pos_beta: f64,
    pub(super) pos_ratio: f64,
    pub(super) neg_alpha: f64,
    pub(super) neg_beta: f64,
}

pub(super) struct AnchorScratch {
    pub(super) es: Vec<f64>,
    pub(super) pos: Vec<f64>,
    pub(super) neg: Vec<f64>,
    pub(super) abs_samples: Vec<f64>,
    pub(super) neg_abs: Vec<f64>,
    pub(super) permutation: Vec<usize>,
    pub(super) permutation_u32: Vec<u32>,
    pub(super) sorted_hits: Vec<usize>,
    pub(super) sorted_hits_u32: Vec<u32>,
    pub(super) gamma_fit: GammaFitScratch,
}

impl AnchorScratch {
    pub(super) fn new(signature_len: usize, permutations: usize) -> Self {
        Self {
            es: Vec::with_capacity(permutations),
            pos: Vec::with_capacity(permutations),
            neg: Vec::with_capacity(permutations),
            abs_samples: Vec::with_capacity(permutations),
            neg_abs: Vec::with_capacity(permutations),
            permutation: Vec::with_capacity(signature_len),
            permutation_u32: Vec::with_capacity(signature_len),
            sorted_hits: Vec::new(),
            sorted_hits_u32: Vec::new(),
            gamma_fit: GammaFitScratch::new(permutations),
        }
    }
}

pub(super) fn blitz_model_cache() -> &'static RwLock<HashMap<BlitzModelCacheKey, BlitzModel>> {
    BLITZ_MODEL_CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

#[cfg(test)]
pub(super) fn clear_blitz_model_cache() {
    if let Some(cache) = BLITZ_MODEL_CACHE.get() {
        cache
            .write()
            .expect("blitz model cache lock should not be poisoned")
            .clear();
    }
}

pub(super) fn model_params_by_size(
    model: &BlitzModel,
    cleaned: &[CleanedPathway],
    options: &BlitzOptions,
) -> Vec<Option<BlitzModelParams>> {
    let max_size = cleaned
        .iter()
        .map(|pathway| pathway.genes.len())
        .max()
        .unwrap_or(0)
        .min(options.max_size);
    let mut params_by_size = vec![None; max_size + 1];
    for pathway in cleaned {
        let size = pathway.genes.len();
        if size < options.min_size || size > options.max_size {
            continue;
        }
        if size >= params_by_size.len() {
            continue;
        }
        if params_by_size[size].is_none() {
            let size_f = size as f64;
            params_by_size[size] = Some(BlitzModelParams {
                pos_alpha: model.alpha_pos.at(size_f),
                pos_beta: model.beta_pos.at(size_f),
                pos_ratio: model.pos_ratio.at(size_f).clamp(0.0, 1.0),
                neg_alpha: model.alpha_neg.at(size_f),
                neg_beta: model.beta_neg.at(size_f),
            });
        }
    }
    params_by_size
}

pub(super) fn finalize_sha256(hasher: Sha256) -> [u8; 32] {
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub(super) fn update_usize_digest(hasher: &mut Sha256, value: usize) {
    hasher.update((value as u64).to_le_bytes());
}

pub(super) fn blitz_signature_digest(signature: &BlitzSignature) -> [u8; 32] {
    let mut hasher = Sha256::new();
    update_usize_digest(&mut hasher, signature.genes.len());
    for score in &signature.abs_scores {
        hasher.update(score.to_bits().to_le_bytes());
    }
    finalize_sha256(hasher)
}

pub(super) fn blitz_model_cache_key(
    signature: &BlitzSignature,
    library: &[CleanedPathway],
    options: &BlitzOptions,
) -> BlitzModelCacheKey {
    BlitzModelCacheKey {
        signature_digest: blitz_signature_digest(signature),
        signature_len: signature.genes.len(),
        max_library_size: max_cleaned_library_size(library),
        permutations: options.permutations,
        anchors: options.anchors,
        processes: options.processes,
        symmetric: options.symmetric,
        seed: options.seed,
        center: options.center,
    }
}

pub(super) fn estimate_model(
    signature: &BlitzSignature,
    library: &[CleanedPathway],
    options: &BlitzOptions,
) -> Result<BlitzModel> {
    let (anchor_sizes, fits) = estimate_anchor_fits(signature, library, options)?;

    let x = anchor_sizes.iter().map(|&v| v as f64).collect::<Vec<_>>();
    let alpha_pos = fits.iter().map(|fit| fit.alpha_pos).collect::<Vec<_>>();
    let beta_pos = fits.iter().map(|fit| fit.beta_pos).collect::<Vec<_>>();
    let alpha_neg = fits.iter().map(|fit| fit.alpha_neg).collect::<Vec<_>>();
    let beta_neg = fits.iter().map(|fit| fit.beta_neg).collect::<Vec<_>>();
    let mut jitter_rng = NumpyMt19937::new(options.seed as u32);
    let jitters = jitter_rng.standard_normals(fits.len());
    // Upstream blitz applies a tiny one-sided jitter before smoothing the
    // positive-tail mixture ratio; keep that quirk isolated here.
    let pos_ratio = fits
        .iter()
        .zip(jitters)
        .map(|(fit, jitter)| (fit.pos_ratio - (0.0001 * jitter).abs()).clamp(0.0, 1.0))
        .collect::<Vec<_>>();

    Ok(BlitzModel {
        alpha_pos: lowess_interpolation(&x, &alpha_pos, 0.6),
        beta_pos: lowess_interpolation(&x, &beta_pos, 0.15),
        pos_ratio: lowess_interpolation(&x, &pos_ratio, 0.5),
        alpha_neg: lowess_interpolation(&x, &alpha_neg, 0.6),
        beta_neg: lowess_interpolation(&x, &beta_neg, 0.15),
    })
}

pub(super) fn estimate_model_with_cache(
    signature: &BlitzSignature,
    library: &[CleanedPathway],
    options: &BlitzOptions,
) -> Result<(BlitzModel, bool)> {
    if !options.signature_cache {
        return estimate_model(signature, library, options).map(|model| (model, false));
    }

    let key = blitz_model_cache_key(signature, library, options);
    if let Some(model) = blitz_model_cache()
        .read()
        .expect("blitz model cache lock should not be poisoned")
        .get(&key)
        .cloned()
    {
        return Ok((model, true));
    }

    let model = estimate_model(signature, library, options)?;
    let mut cache = blitz_model_cache()
        .write()
        .expect("blitz model cache lock should not be poisoned");
    if let Some(model) = cache.get(&key).cloned() {
        return Ok((model, true));
    }
    cache.insert(key, model.clone());
    Ok((model, false))
}

pub(super) fn estimate_anchor_fits(
    signature: &BlitzSignature,
    library: &[CleanedPathway],
    options: &BlitzOptions,
) -> Result<(Vec<usize>, Vec<AnchorFit>)> {
    let max_library_size = max_cleaned_library_size(library);
    let anchor_sizes = anchor_set_sizes(max_library_size, signature.genes.len(), options.anchors);
    if anchor_sizes.is_empty() {
        bail!("blitz calibration produced no valid anchor set sizes.");
    }
    let processes = options.processes.max(1);
    let fits = if processes == 1 {
        let mut rng = NumpyMt19937::new(options.seed as u32);
        let mut scratch = AnchorScratch::new(signature.abs_scores.len(), options.permutations);
        let mut fits = Vec::with_capacity(anchor_sizes.len());
        for &size in &anchor_sizes {
            fits.push(estimate_anchor(
                signature,
                size,
                options,
                &mut rng,
                &mut scratch,
            )?);
        }
        fits
    } else {
        // Anchor jobs are partitioned deterministically because the reference
        // traces depend on exact RNG consumption, not just aggregate results.
        let worker_count = processes.min(anchor_sizes.len());
        let mut workers = vec![NumpyMt19937::new(options.seed as u32); worker_count];
        let mut per_worker: Vec<Vec<(usize, usize)>> = vec![Vec::new(); worker_count];
        for (i, &size) in anchor_sizes.iter().enumerate() {
            per_worker[reference_worker_index(i, worker_count)].push((i, size));
        }
        let mut out: Vec<Option<AnchorFit>> = vec![None; anchor_sizes.len()];
        let worker_results = per_worker
            .into_par_iter()
            .zip(workers.par_iter_mut())
            .map(|(jobs, rng)| {
                let mut scratch =
                    AnchorScratch::new(signature.abs_scores.len(), options.permutations);
                jobs.into_iter()
                    .map(|(idx, size)| {
                        estimate_anchor(signature, size, options, rng, &mut scratch)
                            .map(|fit| (idx, fit))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        for worker in worker_results {
            for (idx, fit) in worker {
                out[idx] = Some(fit);
            }
        }
        out.into_iter()
            .map(|fit| fit.expect("every anchor fit should be populated"))
            .collect()
    };
    Ok((anchor_sizes, fits))
}

pub(super) fn reference_worker_index(task_idx: usize, worker_count: usize) -> usize {
    if worker_count == 4 {
        if task_idx < 4 {
            task_idx
        } else {
            [1, 2, 0, 3][(task_idx - 4) % 4]
        }
    } else {
        task_idx % worker_count
    }
}

pub(super) fn anchor_set_sizes(
    max_library_size: usize,
    signature_len: usize,
    anchors: usize,
) -> Vec<usize> {
    let mut values = Vec::new();
    if anchors == 1 {
        values.push(1);
    } else {
        for i in 0..anchors {
            let value =
                1.0 + (max_library_size.saturating_sub(1)) as f64 * i as f64 / (anchors - 1) as f64;
            values.push(value as usize);
        }
    }
    values.extend([
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        12,
        16,
        20,
        30,
        40,
        50,
        60,
        70,
        80,
        100,
        max_library_size + 10,
        max_library_size + 30,
    ]);
    values.sort_unstable();
    values.dedup();
    values
        .into_iter()
        .filter(|&size| size > 0 && size < signature_len)
        .collect()
}

pub(super) fn estimate_anchor(
    signature: &BlitzSignature,
    set_size: usize,
    options: &BlitzOptions,
    rng: &mut NumpyMt19937,
    scratch: &mut AnchorScratch,
) -> Result<AnchorFit> {
    scratch.es.clear();
    if let Ok(n_u32) = u32::try_from(signature.abs_scores.len()) {
        for _ in 0..options.permutations {
            let hits = rng.choice_without_replacement_u32_into(
                n_u32,
                set_size,
                &mut scratch.permutation_u32,
            );
            let value = enrichment_score_for_hits_u32(
                &signature.abs_scores,
                hits,
                &mut scratch.sorted_hits_u32,
            );
            if value.is_finite() {
                scratch.es.push(value);
            }
        }
    } else {
        for _ in 0..options.permutations {
            let hits = rng.choice_without_replacement_into(
                signature.abs_scores.len(),
                set_size,
                &mut scratch.permutation,
            );
            let value =
                enrichment_score_for_hits(&signature.abs_scores, hits, &mut scratch.sorted_hits);
            if value.is_finite() {
                scratch.es.push(value);
            }
        }
    }
    if scratch.es.is_empty() {
        bail!("blitz calibration generated no finite enrichment scores for set size {set_size}.");
    }
    scratch.pos.clear();
    scratch.neg.clear();
    for &value in &scratch.es {
        if value > 0.0 {
            scratch.pos.push(value);
        } else if value < 0.0 {
            scratch.neg.push(value);
        }
    }
    let mut symmetric = options.symmetric;
    if (scratch.neg.len() < 250 || scratch.pos.len() < 250) && !symmetric {
        // Very small one-sided samples make separate gamma fits noisy; the
        // symmetric fallback borrows both tails while preserving the sign ratio.
        symmetric = true;
    }

    let (pos_fit, neg_fit) = if symmetric {
        scratch.abs_samples.clear();
        scratch.abs_samples.extend(
            scratch
                .es
                .iter()
                .copied()
                .filter(|v| *v != 0.0)
                .map(f64::abs),
        );
        let fit = fit_gamma_floc0_with_scratch(&scratch.abs_samples, &mut scratch.gamma_fit)?;
        (fit.clone(), fit)
    } else {
        let pos_fit = fit_gamma_floc0_with_scratch(&scratch.pos, &mut scratch.gamma_fit)?;
        scratch.neg_abs.clear();
        scratch.neg_abs.extend(scratch.neg.iter().map(|v| -*v));
        let neg_fit = fit_gamma_floc0_with_scratch(&scratch.neg_abs, &mut scratch.gamma_fit)?;
        (pos_fit, neg_fit)
    };

    let denom = scratch.pos.len() + scratch.neg.len();
    let pos_ratio = if denom == 0 {
        0.5
    } else {
        scratch.pos.len() as f64 / denom as f64
    };

    Ok(AnchorFit {
        alpha_pos: pos_fit.alpha,
        beta_pos: pos_fit.beta,
        alpha_neg: neg_fit.alpha,
        beta_neg: neg_fit.beta,
        pos_ratio,
    })
}
