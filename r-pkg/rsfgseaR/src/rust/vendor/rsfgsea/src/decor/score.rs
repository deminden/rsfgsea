//! Weighted enrichment scores and batched null counts.

use super::DecorWorking;
use crate::core::ScoreType;
use crate::fastgsea_compat::NullTally;
use anyhow::{Result, bail};

pub(super) const DECOR_BATCH_MIN_GROUP_PATHWAYS: usize = 16;

#[inline]
pub fn calculate_es_decor(
    stats: &[f64],
    hits: &[usize],
    penalty: &[f64],
    n_total: usize,
    score_type: ScoreType,
) -> Result<(f64, usize)> {
    if hits.len() != penalty.len() {
        bail!(
            "decor redundancy length mismatch: got {} redundancy values for {} hits",
            penalty.len(),
            hits.len()
        );
    }
    if hits.is_empty() {
        return Ok((0.0, 0));
    }

    let m = hits.len();
    if m == n_total {
        return Ok((0.0, hits[0]));
    }

    Ok(calculate_es_decor_prechecked(
        stats, hits, penalty, n_total, score_type,
    ))
}

#[inline]
pub(super) fn calculate_es_decor_prechecked(
    stats: &[f64],
    hits: &[usize],
    penalty: &[f64],
    n_total: usize,
    score_type: ScoreType,
) -> (f64, usize) {
    debug_assert_eq!(hits.len(), penalty.len());
    if hits.is_empty() {
        return (0.0, 0);
    }

    let m = hits.len();
    if m == n_total {
        return (0.0, hits[0]);
    }

    let mut nr = 0.0_f64;
    for i in 0..m {
        nr += stats[hits[i]].abs() * penalty[i];
    }

    let mut max_p = f64::NEG_INFINITY;
    let mut min_p = f64::INFINITY;
    let mut max_i = 0usize;
    let mut min_i = 0usize;
    let mut csum = 0.0;
    let denom = (n_total - m) as f64;
    let inv_m = 1.0 / m as f64;
    let nr_is_zero = nr == 0.0;

    for i in 0..m {
        let adj_i = stats[hits[i]].abs() * penalty[i];
        csum += adj_i;
        let r_cum = if nr_is_zero {
            (i + 1) as f64 * inv_m
        } else {
            csum / nr
        };
        let miss = (hits[i] - i) as f64 / denom;
        let top = r_cum - miss;
        let bottom = if nr_is_zero {
            top - inv_m
        } else {
            top - adj_i / nr
        };
        if top > max_p {
            max_p = top;
            max_i = i;
        }
        if bottom < min_p {
            min_p = bottom;
            min_i = i;
        }
    }

    match score_type {
        ScoreType::Std => {
            if max_p == -min_p {
                (0.0, hits[0])
            } else if max_p > -min_p {
                (max_p, hits[max_i])
            } else {
                (min_p, hits[min_i])
            }
        }
        ScoreType::Pos => (max_p, hits[max_i]),
        ScoreType::Neg => (min_p, hits[min_i]),
    }
}

#[derive(Default)]
pub(super) struct DecorBatchScratch {
    pub(super) nr: Vec<f64>,
    pub(super) csum: Vec<f64>,
    pub(super) max_p: Vec<f64>,
    pub(super) min_p: Vec<f64>,
}

pub(super) struct DecorRuntimeSizeGroup {
    pub(super) size: usize,
    pub(super) work_indices: Vec<usize>,
    pub(super) observed_es: Vec<f64>,
    pub(super) penalties_rank_major: Vec<f64>,
    pub(super) use_batched: bool,
}

impl DecorRuntimeSizeGroup {
    pub(super) fn from_indices(
        size: usize,
        work_indices: Vec<usize>,
        work: &[DecorWorking],
    ) -> Self {
        let use_batched = work_indices.len() >= DECOR_BATCH_MIN_GROUP_PATHWAYS;
        let observed_es = if use_batched {
            work_indices
                .iter()
                .map(|&idx| work[idx].es)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut penalties_rank_major = if use_batched {
            Vec::with_capacity(size * work_indices.len())
        } else {
            Vec::new()
        };
        if use_batched {
            // Transpose per-pathway penalties into rank-major order.
            #[allow(clippy::needless_range_loop)]
            for rank_idx in 0..size {
                for &work_idx in &work_indices {
                    penalties_rank_major.push(work[work_idx].penalty[rank_idx]);
                }
            }
        }
        Self {
            size,
            work_indices,
            observed_es,
            penalties_rank_major,
            use_batched,
        }
    }
}

impl DecorBatchScratch {
    pub(super) fn reset(&mut self, n_pathways: usize) {
        self.nr.clear();
        self.nr.resize(n_pathways, 0.0);
        self.csum.clear();
        self.csum.resize(n_pathways, 0.0);
        self.max_p.clear();
        self.max_p.resize(n_pathways, f64::NEG_INFINITY);
        self.min_p.clear();
        self.min_p.resize(n_pathways, f64::INFINITY);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_decor_batched_counts(
    stats_abs: &[f64],
    selected: &[usize],
    penalties_rank_major: &[f64],
    observed_es: &[f64],
    n_total: usize,
    score_type: ScoreType,
    counts: &mut [NullTally],
    scratch: &mut DecorBatchScratch,
) {
    let m = selected.len();
    let n_pathways = observed_es.len();
    debug_assert_eq!(counts.len(), n_pathways);
    debug_assert_eq!(penalties_rank_major.len(), m * n_pathways);
    if m == 0 || n_pathways == 0 {
        return;
    }

    scratch.reset(n_pathways);
    for (rank_idx, &hit_idx) in selected.iter().enumerate() {
        let base = stats_abs[hit_idx];
        let row = &penalties_rank_major[rank_idx * n_pathways..(rank_idx + 1) * n_pathways];
        for (nr, &penalty) in scratch.nr.iter_mut().zip(row) {
            *nr += base * penalty;
        }
    }

    let denom = (n_total - m) as f64;
    let inv_m = 1.0 / m as f64;
    for (rank_idx, &hit_idx) in selected.iter().enumerate() {
        let base = stats_abs[hit_idx];
        let miss = (hit_idx - rank_idx) as f64 / denom;
        let row = &penalties_rank_major[rank_idx * n_pathways..(rank_idx + 1) * n_pathways];

        let without_weight = (rank_idx + 1) as f64 * inv_m - miss;
        let totals = scratch.csum.iter_mut().zip(&scratch.nr);
        let extremes = scratch.max_p.iter_mut().zip(&mut scratch.min_p);
        for ((&penalty, (csum, &nr)), (max_p, min_p)) in row.iter().zip(totals).zip(extremes) {
            let adj = base * penalty;
            *csum += adj;
            // Plain selects instead of branches, so that the loop vectorizes.
            let no_weight = nr == 0.0;
            let weighted = *csum / nr - miss;
            let top = if no_weight { without_weight } else { weighted };
            let step = adj / nr;
            let bottom = top - if no_weight { inv_m } else { step };
            *max_p = if top > *max_p { top } else { *max_p };
            *min_p = if bottom < *min_p { bottom } else { *min_p };
        }
    }

    let extremes = scratch.max_p.iter().zip(&scratch.min_p);
    for ((count, &observed), (&max_p, &min_p)) in counts.iter_mut().zip(observed_es).zip(extremes) {
        let null_es = match score_type {
            ScoreType::Std if max_p == -min_p => 0.0,
            ScoreType::Std if max_p > -min_p => max_p,
            ScoreType::Std => min_p,
            ScoreType::Pos => max_p,
            ScoreType::Neg => min_p,
        };
        count.record(null_es, observed);
    }
}
