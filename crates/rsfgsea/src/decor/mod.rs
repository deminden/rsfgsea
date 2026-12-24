//! Decor: GSEA with hits weighted down when they are redundant within a pathway.

mod cache;
mod expression;
mod formula;
mod score;
mod tail;

use crate::algo::resolve_rng_seed;
use crate::algo_support::{
    apply_bh_adjustment, build_gene_index, compute_nes, leading_edge, mode_fraction_count,
    multilevel_error, selected_tail_count, should_refine_multilevel, simple_log2err,
    warn_prepare_stats,
};
use crate::core::{DecorOptions, EnrichmentResult, Pathway, RankedList};
use crate::options::FgseaOptions;
use crate::rng_compat::{RLecuyerCmrgSeedCompat, RSampleKind, RUniform};
use anyhow::Result;
use rayon::prelude::*;
use score::{
    DecorBatchScratch, DecorNullCounts, DecorRuntimeSizeGroup, calculate_es_decor_prechecked,
    update_decor_batched_counts, update_decor_null_count,
};
use std::collections::{BTreeMap, HashMap};
use tail::{decor_pathway_seed, run_decor_adaptive_tail, run_decor_multilevel_tail};

pub use crate::legacy::decor::*;
pub use cache::{
    DecorCache, DecorCacheCompatibility, DecorCacheExpectedMetadata, DecorCacheMetadata,
    DecorCacheStatus, DecorPathwayScores, ensure_decor_cache_for_paths, file_sha256,
    read_decor_cache, validate_decor_cache, write_decor_cache_atomic,
};
pub use expression::build_decor_cache_from_expression;
pub use formula::DecorFormulaContext;
pub use score::calculate_es_decor;
pub use tail::DecorTailReliabilityOptions;

struct DecorWorking {
    pathway_name: String,
    size: usize,
    hits: Vec<usize>,
    penalty: Vec<f64>,
    es: f64,
    peak_idx: usize,
    n_le_es: usize,
    n_ge_es: usize,
    n_le_zero: usize,
    n_ge_zero: usize,
    le_zero_sum: f64,
    ge_zero_sum: f64,
    nes: Option<f64>,
    p_value: f64,
    padj: Option<f64>,
    log2err: Option<f64>,
}

/// Run redundancy-weighted (decor) GSEA against a prepared cache.
///
/// `tail_reliability` reruns fragile extreme tails with more samples and seeds.
/// It only applies to multilevel runs.
pub fn run_decor(
    ranks: &RankedList,
    pathways: &[Pathway],
    cache: &DecorCache,
    options: &DecorOptions,
    run: &FgseaOptions,
    tail_reliability: Option<DecorTailReliabilityOptions>,
) -> Result<Vec<EnrichmentResult>> {
    let FgseaOptions {
        n_perm,
        multilevel: allow_multilevel,
        score_type,
        gsea_param,
        ..
    } = *run;
    let seed = resolve_rng_seed(run.seed);
    let formula_context = DecorFormulaContext::from_cache(cache, options)?;
    let gene_to_idx = build_gene_index(ranks);
    let n_total = ranks.len();
    warn_prepare_stats(ranks, score_type);
    let min_size = run.min_size.max(1);
    let max_size = run.max_size.min(n_total.saturating_sub(1));
    let eps = run.eps.clamp(0.0, 1.0);
    let sample_size = run.sample_size.max(3);
    let (_abs_weights, scaled_scores, _ns_total) = ranks.prepare(gsea_param);
    let simple_stats: Vec<f64> = scaled_scores.iter().map(|&v| v as f64).collect();
    let simple_stats_abs: Vec<f64> = simple_stats.iter().map(|v| v.abs()).collect();

    // Observed pathways keep their pathway-specific decor penalties; the
    // permutation calibration below preserves pathway size while drawing rank
    // positions from the same score profile.
    let mut work: Vec<DecorWorking> = pathways
        .par_iter()
        .map(|pw| {
            let (hits, redundancy) = extract_decor_hits(pw, &gene_to_idx, cache);
            if hits.len() < min_size || hits.len() > max_size {
                return Ok(None);
            }
            let penalty = formula_context.penalties_for(&redundancy)?;
            let (es, peak_idx) =
                calculate_es_decor_prechecked(&simple_stats, &hits, &penalty, n_total, score_type);
            Ok(Some(DecorWorking {
                pathway_name: pw.name.clone(),
                size: hits.len(),
                hits,
                penalty,
                es,
                peak_idx,
                n_le_es: 0,
                n_ge_es: 0,
                n_le_zero: 0,
                n_ge_zero: 0,
                le_zero_sum: 0.0,
                ge_zero_sum: 0.0,
                nes: None,
                p_value: f64::NAN,
                padj: None,
                log2err: None,
            }))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();

    if n_perm > 0 && !work.is_empty() {
        let mut size_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, w) in work.iter().enumerate() {
            size_groups.entry(w.size).or_default().push(idx);
        }
        let runtime_groups = size_groups
            .into_iter()
            .map(|(size, indices)| DecorRuntimeSizeGroup::from_indices(size, indices, &work))
            .collect::<Vec<_>>();

        // Size groups reuse sampled hit-position profiles across pathways with
        // identical cardinality, while batched groups avoid repeated ES scans.
        let grouped_counts = runtime_groups
            .par_iter()
            .enumerate()
            .map(|(group_idx, group)| {
                let n_pathways = group.work_indices.len();
                let mut counts = vec![DecorNullCounts::default(); n_pathways];
                let mut rng =
                    RLecuyerCmrgSeedCompat::from_r_set_seed(decor_pathway_seed(seed, group.size));
                let mut scratch = DecorBatchScratch::default();
                for _ in 0..n_perm {
                    let mut selected = rng.sample_int_no_replace_with_kind(
                        n_total,
                        group.size,
                        RSampleKind::Rejection,
                    );
                    for idx in &mut selected {
                        *idx -= 1;
                    }
                    selected.sort_unstable();
                    if group.use_batched {
                        update_decor_batched_counts(
                            &simple_stats_abs,
                            &selected,
                            &group.penalties_rank_major,
                            &group.observed_es,
                            n_total,
                            score_type,
                            &mut counts,
                            &mut scratch,
                        );
                    } else {
                        for (count, work_idx) in counts.iter_mut().zip(group.work_indices.iter()) {
                            let w = &work[*work_idx];
                            let (rand_es, _) = calculate_es_decor_prechecked(
                                &simple_stats,
                                &selected,
                                &w.penalty,
                                n_total,
                                score_type,
                            );
                            update_decor_null_count(count, rand_es, w.es);
                        }
                    }
                }
                (group_idx, counts)
            })
            .collect::<Vec<_>>();

        for (group_idx, counts) in grouped_counts {
            let group = &runtime_groups[group_idx];
            for (&work_idx, counts) in group.work_indices.iter().zip(counts) {
                let w = &mut work[work_idx];
                w.n_le_es = counts.n_le_es;
                w.n_ge_es = counts.n_ge_es;
                w.n_le_zero = counts.n_le_zero;
                w.n_ge_zero = counts.n_ge_zero;
                w.le_zero_sum = counts.le_zero_sum;
                w.ge_zero_sum = counts.ge_zero_sum;
            }
        }
    }

    let mut n_more_extreme_vec = vec![0u64; work.len()];
    let mut mode_fraction_vec = vec![0u64; work.len()];

    for (idx, w) in work.iter_mut().enumerate() {
        let le_zero_mean = if w.n_le_zero > 0 {
            w.le_zero_sum / w.n_le_zero as f64
        } else {
            0.0
        };
        let ge_zero_mean = if w.n_ge_zero > 0 {
            w.ge_zero_sum / w.n_ge_zero as f64
        } else {
            0.0
        };
        w.nes = compute_nes(w.es, score_type, le_zero_mean, ge_zero_mean);
        if w.nes.is_some() {
            let p_le = (w.n_le_es + 1) as f64 / (w.n_le_zero + 1) as f64;
            let p_ge = (w.n_ge_es + 1) as f64 / (w.n_ge_zero + 1) as f64;
            w.p_value = p_le.min(p_ge).max(eps);
        }
        let n_more_extreme =
            selected_tail_count(score_type, w.es, w.n_le_es as u64, w.n_ge_es as u64);
        let mode_fraction =
            mode_fraction_count(score_type, w.es, w.n_le_zero as u64, w.n_ge_zero as u64);
        n_more_extreme_vec[idx] = n_more_extreme;
        mode_fraction_vec[idx] = mode_fraction;
        w.log2err = if w.p_value.is_finite() && mode_fraction > 0 {
            simple_log2err(n_more_extreme, n_perm)
        } else {
            None
        };
        if allow_multilevel && mode_fraction < 10 {
            w.p_value = f64::NAN;
            w.nes = None;
            w.log2err = None;
        }
    }

    if allow_multilevel && n_perm > 0 && !work.is_empty() {
        // Simple permutations estimate the mode denominator; multilevel then
        // estimates the conditional tail and rescales back to the full p-value.
        let mut refine_indices = work
            .iter()
            .enumerate()
            .filter_map(|(idx, w)| {
                (w.p_value.is_finite()
                    && should_refine_multilevel(
                        n_more_extreme_vec[idx],
                        mode_fraction_vec[idx],
                        n_perm,
                        sample_size,
                        w.p_value,
                    ))
                .then_some(idx)
            })
            .collect::<Vec<_>>();

        // Largest first, so that no big pathway runs alone at the end.
        refine_indices.sort_by_key(|&idx| std::cmp::Reverse(work[idx].size));
        let multilevel_results = refine_indices
            .into_iter()
            .par_bridge()
            .map(|idx| {
                let denom_prob = (mode_fraction_vec[idx] + 1) as f64 / (n_perm + 1) as f64;
                let eps_tail = eps * denom_prob;
                let seed = decor_pathway_seed(seed, idx.wrapping_add(1_000_003)) as u64;
                let estimate = run_decor_multilevel_tail(
                    &simple_stats_abs,
                    &work[idx].penalty,
                    n_total,
                    work[idx].es,
                    score_type,
                    sample_size,
                    seed,
                    eps_tail,
                );
                (idx, denom_prob, estimate)
            })
            .collect::<Vec<_>>();

        for (idx, denom_prob, estimate) in multilevel_results {
            let Some(estimate) = estimate else {
                continue;
            };
            if denom_prob <= 0.0 || !estimate.p_tail.is_finite() {
                continue;
            }
            let refined = (estimate.p_tail / denom_prob).min(1.0);
            if refined < eps {
                work[idx].p_value = eps;
                work[idx].log2err = None;
            } else {
                work[idx].p_value = refined;
                work[idx].log2err = Some(multilevel_error(refined, sample_size));
            }
        }

        if let Some(options) = tail_reliability {
            // The optional reliability pass reruns fragile extreme tails across
            // independent seeds and keeps an empirical error estimate.
            let options = options.normalized(sample_size);
            let error_trigger_pvalue_window = (options.pvalue_threshold * 10.0).clamp(1e-3, 1.0);
            let adaptive_indices = work
                .iter()
                .enumerate()
                .filter_map(|(idx, w)| {
                    let triggered_by_p = w.p_value.is_finite()
                        && w.p_value > 0.0
                        && w.p_value <= options.pvalue_threshold;
                    let triggered_by_err = w.p_value.is_finite()
                        && w.p_value > 0.0
                        && w.p_value <= error_trigger_pvalue_window
                        && w.log2err
                            .is_some_and(|log2err| log2err >= options.log2err_threshold);
                    (mode_fraction_vec[idx] >= 10 && (triggered_by_p || triggered_by_err))
                        .then_some(idx)
                })
                .collect::<Vec<_>>();

            let adaptive_results = adaptive_indices
                .par_iter()
                .filter_map(|&idx| {
                    let denom_prob = (mode_fraction_vec[idx] + 1) as f64 / (n_perm + 1) as f64;
                    run_decor_adaptive_tail(
                        &simple_stats_abs,
                        &work[idx],
                        n_total,
                        score_type,
                        seed,
                        idx,
                        denom_prob,
                        eps,
                        options,
                    )
                    .map(|result| (idx, result))
                })
                .collect::<Vec<_>>();

            for (idx, result) in adaptive_results {
                work[idx].p_value = result.p_value;
                work[idx].log2err = result.log2err;
            }
        }
    }

    let mut final_results: Vec<EnrichmentResult> = work
        .into_iter()
        .map(|w| EnrichmentResult {
            pathway_name: w.pathway_name,
            size: w.size,
            es: w.es,
            nes: w.nes,
            p_value: w.p_value,
            padj: w.padj,
            log2err: w.log2err,
            leading_edge: leading_edge(&w.hits, w.peak_idx, w.es, score_type, ranks),
        })
        .collect();
    apply_bh_adjustment(&mut final_results);
    final_results.sort_by(|a, b| a.pathway_name.cmp(&b.pathway_name));
    Ok(final_results)
}

fn extract_decor_hits(
    pathway: &Pathway,
    gene_to_idx: &HashMap<String, usize>,
    cache: &DecorCache,
) -> (Vec<usize>, Vec<f64>) {
    let Some(scores) = cache.pathways.get(&pathway.name) else {
        return (Vec::new(), Vec::new());
    };
    let redundancy_by_gene: HashMap<&str, f64> = scores
        .genes
        .iter()
        .zip(scores.redundancy.iter())
        .map(|(gene, redundancy)| (gene.as_str(), *redundancy as f64))
        .collect();
    let mut hit_pairs: Vec<(usize, f64)> = pathway
        .genes
        .iter()
        .filter_map(|gene| {
            let idx = gene_to_idx.get(gene)?;
            let redundancy = redundancy_by_gene.get(gene.as_str())?;
            Some((*idx, *redundancy))
        })
        .collect();
    hit_pairs.sort_by_key(|(idx, _)| *idx);
    hit_pairs.dedup_by_key(|(idx, _)| *idx);
    hit_pairs.into_iter().unzip()
}

#[cfg(test)]
mod tests;
