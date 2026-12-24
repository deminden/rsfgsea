//! Cumulative GSEA statistics and permutation nulls, ported from fgsea's C++.
//!
//! One draw of the largest set size gives the enrichment scores of every
//! smaller size as well, so all pathways share each permutation.

#![allow(clippy::needless_range_loop)]

use crate::core::ScoreType;
use crate::rng_compat::{Mt19937Compat, combination, uid_wrapper};
use core::range::Range;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ops::{Add, AddAssign};

const EPS: f64 = 1e-13;

/// Square-root decomposition with fast range add and point query.
struct SegmentTree<T> {
    t: Vec<T>,
    b: Vec<T>,
    k2: usize,
    log_k: usize,
    block_mask: usize,
}

impl<T: Copy + Default + Add<Output = T> + AddAssign> SegmentTree<T> {
    #[inline(always)]
    fn new(n: usize) -> Self {
        let mut k = 1usize;
        let mut log_k = 0usize;
        while k * k < n {
            k <<= 1;
            log_k += 1;
        }
        let k2 = (n - 1) / k + 1;
        Self {
            t: vec![T::default(); k * k],
            b: vec![T::default(); k2],
            k2,
            log_k,
            block_mask: k - 1,
        }
    }

    /// Add `delta` to every element from `p` on.
    #[inline(always)]
    fn inc(&mut self, mut p: usize, delta: T) {
        let block_end = p - (p & self.block_mask) + self.block_mask + 1;
        while p < block_end {
            self.t[p] += delta;
            p += 1;
        }
        let mut p1 = p >> self.log_k;
        while p1 < self.k2 {
            self.b[p1] += delta;
            p1 += 1;
        }
    }

    /// Value at `r - 1`, or zero for `r == 0`.
    #[inline(always)]
    fn query_r(&self, r: usize) -> T {
        if r == 0 {
            return T::default();
        }
        let r = r - 1;
        self.t[r] + self.b[r >> self.log_k]
    }
}

fn order(x: &[usize]) -> Vec<usize> {
    let mut res: Vec<usize> = (0..x.len()).collect();
    res.sort_by_key(|&i| x[i]);
    res
}

fn ranks_from_order(ord: &[usize]) -> Vec<usize> {
    let mut res = vec![0usize; ord.len()];
    for (i, &v) in ord.iter().enumerate() {
        res[v] = i;
    }
    res
}

fn gsea_stats1(
    stats: &[f64],
    selected_stats: &[usize], // 1-based
    selected_order: &[usize],
    gsea_param: f64,
    rev: bool,
) -> Vec<f64> {
    let n = stats.len();
    let k = selected_stats.len();
    let mut res = vec![0.0; k];

    let mut xs = SegmentTree::<i64>::new(k + 1);
    let mut ys = SegmentTree::<f64>::new(k + 1);

    let mut selected_ranks = ranks_from_order(selected_order);

    if !rev {
        let mut prev = -1i64;
        for i in 0..k {
            let j = selected_order[i];
            let t = selected_stats[j] as i64 - 1;
            xs.inc(i, t - prev);
            prev = t;
        }
        xs.inc(k, (n as i64) - 1 - prev);
    } else {
        let mut prev = n as i64;
        for i in 0..k {
            selected_ranks[i] = k - 1 - selected_ranks[i];
            let j = selected_order[k - 1 - i];
            let t = selected_stats[j] as i64 - 1;
            xs.inc(i, prev - t);
            prev = t;
        }
        xs.inc(k, prev);
    }

    let mut st_prev = vec![0isize; k + 2];
    let mut st_next = vec![0isize; k + 2];

    let k1 = ((k + 1) as f64).sqrt() as usize;
    let k2 = (k + 1) / k1 + 1;
    let mut block_summit = vec![0usize; k2];
    let mut block_start = vec![0usize; k2];
    let mut block_end = vec![0usize; k2];

    let mut i = 0usize;
    while i <= k + 1 {
        let block = i / k1;
        block_start[block] = i;
        block_end[block] = (i + k1 - 1).min(k + 1);
        for j in 1..=block_end[block] - i {
            st_prev[i + j] = (i + j - 1) as isize;
            st_next[i + j - 1] = (i + j) as isize;
        }
        st_prev[i] = i as isize;
        st_next[block_end[block]] = block_end[block] as isize;
        block_summit[block] = block_end[block];
        i += k1;
    }

    let mut stat_eps = 1e-5_f64;
    for &idx in selected_stats {
        let t = idx - 1;
        let xx = stats[t].abs();
        if xx > 0.0 {
            stat_eps = stat_eps.min(xx);
        }
    }
    stat_eps /= 1024.0;

    let unit_param = (gsea_param - 1.0).abs() < 1e-15;
    let mut nr = 0.0;
    for i in 0..k {
        let t = selected_stats[i] - 1;
        let t_rank = selected_ranks[i];
        let adj_stat = if unit_param {
            stats[t].abs().max(stat_eps)
        } else {
            (stats[t].abs().max(stat_eps)).powf(gsea_param)
        };

        xs.inc(t_rank, -1);
        ys.inc(t_rank, adj_stat);
        nr += adj_stat;

        let m = i + 1;
        let cur_block = (t_rank + 1) / k1;
        let b_s = block_start[cur_block];
        let b_e = block_end[cur_block];
        let mut cur_top = t_rank.max(b_s);

        for c in (t_rank + 1)..=b_e {
            let xc = xs.query_r(c) as f64;
            let yc = ys.query_r(c);

            let mut b = cur_top;
            let mut xb = xs.query_r(b) as f64;
            let mut yb = ys.query_r(b);

            while st_prev[cur_top] != cur_top as isize {
                let a = st_prev[cur_top] as usize;
                let xa = xs.query_r(a) as f64;
                let ya = ys.query_r(a);
                let mut pr = (xb - xa) * (yc - yb) - (yb - ya) * (xc - xb);
                if yc - ya < EPS {
                    pr = 0.0;
                }
                if pr <= 0.0 {
                    break;
                }
                cur_top = a;
                st_next[b] = -1;
                b = a;
                xb = xa;
                yb = ya;
            }

            st_prev[c] = cur_top as isize;
            st_next[cur_top] = c as isize;
            cur_top = c;
            if st_next[c] != -1 {
                break;
            }
        }

        let coef = (n - m) as f64 / nr;
        block_summit[cur_block] = block_summit[cur_block].max(cur_top);
        let mut max_p: f64 = 0.0;

        for block in 0..k2 {
            let mut cur_summit = block_summit[block];
            let mut cur_dist = ys.query_r(cur_summit) * coef - xs.query_r(cur_summit) as f64;

            loop {
                let next_summit = st_prev[cur_summit] as usize;
                let next_dist = ys.query_r(next_summit) * coef - xs.query_r(next_summit) as f64;
                if next_dist <= cur_dist {
                    break;
                }
                cur_dist = next_dist;
                cur_summit = next_summit;
            }

            block_summit[block] = cur_summit;
            max_p = max_p.max(cur_dist);
        }

        max_p /= (n - m) as f64;
        res[i] = max_p;
    }

    res
}

/// Enrichment score of every prefix of `selected_stats` (1-based positions).
fn calc_gsea_stat_cumulative(
    stats: &[f64],
    selected_stats: &[usize],
    gsea_param: f64,
    score_type: ScoreType,
) -> Vec<f64> {
    let selected_order = order(selected_stats);
    let one_sided = |rev| gsea_stats1(stats, selected_stats, &selected_order, gsea_param, rev);
    match score_type {
        ScoreType::Std => {
            let mut res = one_sided(false);
            for (up, down) in res.iter_mut().zip(one_sided(true)) {
                if *up == down {
                    *up = 0.0;
                } else if *up < down {
                    *up = -down;
                }
            }
            res
        }
        ScoreType::Pos => one_sided(false),
        ScoreType::Neg => one_sided(true).into_iter().map(|v| -v).collect(),
    }
}

/// Null scores of one pathway, counted against its observed score and zero.
#[derive(Clone, Copy, Default)]
pub struct NullTally {
    pub le_es: usize,
    pub ge_es: usize,
    pub le_zero: usize,
    pub ge_zero: usize,
    pub le_zero_sum: f64,
    pub ge_zero_sum: f64,
}

impl NullTally {
    #[inline(always)]
    pub fn record(&mut self, null_es: f64, observed_es: f64) {
        self.le_es += usize::from(null_es <= observed_es);
        self.ge_es += usize::from(null_es >= observed_es);
        if null_es <= 0.0 {
            self.le_zero += 1;
            self.le_zero_sum += null_es;
        }
        if null_es >= 0.0 {
            self.ge_zero += 1;
            self.ge_zero_sum += null_es;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.le_es += other.le_es;
        self.ge_es += other.ge_es;
        self.le_zero += other.le_zero;
        self.ge_zero += other.ge_zero;
        self.le_zero_sum += other.le_zero_sum;
        self.ge_zero_sum += other.ge_zero_sum;
    }
}

/// Inputs shared by the permutation drivers.
#[derive(Clone, Copy)]
pub struct NullRequest<'a> {
    pub stats: &'a [f64],
    pub gsea_param: f64,
    pub pathway_scores: &'a [f64],
    pub pathway_sizes: &'a [usize],
    pub iterations: usize,
    pub seed: u64,
    pub score_type: ScoreType,
}

struct SizeGroup {
    score_index: usize,
    pathway_indices: Vec<usize>,
}

fn grouped_score_indices(pathway_sizes: &[usize]) -> Vec<SizeGroup> {
    let mut by_score_index: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (pathway_idx, &pathway_size) in pathway_sizes.iter().enumerate() {
        by_score_index
            .entry(pathway_size - 1)
            .or_default()
            .push(pathway_idx);
    }
    by_score_index
        .into_iter()
        .map(|(score_index, pathway_indices)| SizeGroup {
            score_index,
            pathway_indices,
        })
        .collect()
}

/// Permutation tallies that match fgsea draw for draw at any thread count.
///
/// The random stream and the order of additions stay serial. Only the tallies
/// of different size groups are updated in parallel.
pub fn simple_null_tallies(request: &NullRequest) -> Vec<NullTally> {
    let NullRequest {
        stats,
        gsea_param,
        pathway_scores,
        pathway_sizes,
        iterations,
        seed,
        score_type,
    } = *request;
    let mut out = vec![NullTally::default(); pathway_sizes.len()];
    let k = pathway_sizes.iter().copied().max().unwrap_or(0);
    if iterations == 0 || k == 0 {
        return out;
    }

    const BLOCK_ITERS: usize = 4096;
    let parallel = rayon::current_num_threads() > 1 && pathway_sizes.len() >= 128;
    let block_iters = if parallel { BLOCK_ITERS } else { 1 };
    let groups = grouped_score_indices(pathway_sizes);
    let mut group_tallies: Vec<Vec<NullTally>> = groups
        .iter()
        .map(|group| vec![NullTally::default(); group.pathway_indices.len()])
        .collect();
    let mut rng = Mt19937Compat::new(seed as u32);
    let mut block: Vec<Vec<f64>> = Vec::with_capacity(block_iters);
    let mut done = 0usize;
    while done < iterations {
        let block_end = (done + block_iters).min(iterations);
        block.clear();
        for _ in done..block_end {
            let selected = combination(1, stats.len(), k, &mut rng);
            block.push(calc_gsea_stat_cumulative(
                stats, &selected, gsea_param, score_type,
            ));
        }
        let update = |tallies: &mut Vec<NullTally>, group: &SizeGroup| {
            for null_es in &block {
                let value = null_es[group.score_index];
                for (tally, &pathway) in tallies.iter_mut().zip(&group.pathway_indices) {
                    tally.record(value, pathway_scores[pathway]);
                }
            }
        };
        if parallel {
            group_tallies
                .par_iter_mut()
                .zip(groups.par_iter())
                .for_each(|(tallies, group)| update(tallies, group));
        } else {
            for (tallies, group) in group_tallies.iter_mut().zip(&groups) {
                update(tallies, group);
            }
        }
        done = block_end;
    }

    for (group, tallies) in groups.iter().zip(group_tallies) {
        for (&pathway, tally) in group.pathway_indices.iter().zip(tallies) {
            out[pathway] = tally;
        }
    }
    out
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn chunk_ranges(iterations: usize) -> Vec<(usize, Range<usize>)> {
    if iterations == 0 {
        return Vec::new();
    }
    let workers = rayon::current_num_threads().max(1);
    let chunks = iterations.min((workers * 8).max(1));
    let base = iterations / chunks;
    let rem = iterations % chunks;
    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for ci in 0..chunks {
        let len = base + usize::from(ci < rem);
        let end = start + len;
        ranges.push((ci, Range { start, end }));
        start = end;
    }
    ranges
}

#[inline]
fn sample_k_small_reuse(
    n: usize,
    k: usize,
    rng: &mut Mt19937Compat,
    marks: &mut [u32],
    stamp: &mut u32,
    out: &mut Vec<usize>,
) {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        marks.fill(0);
        *stamp = 1;
    }
    out.clear();
    while out.len() < k {
        let x = uid_wrapper(1, n, rng);
        let idx = x - 1;
        if marks[idx] != *stamp {
            marks[idx] = *stamp;
            out.push(x);
        }
    }
}

/// Permutation tallies with one random stream per chunk of iterations.
///
/// Faster on many cores, but the draws depend on the thread count, so they do
/// not match fgsea. Callers must opt in.
pub fn simple_null_tallies_per_chunk_streams(request: &NullRequest) -> Vec<NullTally> {
    let NullRequest {
        stats,
        gsea_param,
        pathway_scores,
        pathway_sizes,
        iterations,
        seed,
        score_type,
    } = *request;
    let n = stats.len();
    let m = pathway_sizes.len();
    let k = pathway_sizes.iter().copied().max().unwrap_or(0);
    let empty = || vec![NullTally::default(); m];
    if iterations == 0 || k == 0 {
        return empty();
    }
    let pool_template: Vec<usize> = (1..=n).collect();

    chunk_ranges(iterations)
        .into_par_iter()
        .map(|(chunk_idx, iteration_range)| {
            let mut out = empty();
            let chunk_seed =
                splitmix64(seed ^ ((chunk_idx as u64) << 1) ^ (iteration_range.start as u64));
            let mut rng = Mt19937Compat::new(chunk_seed as u32);
            let mut pool = pool_template.clone();
            let mut marks = vec![0u32; n];
            let mut stamp = 0u32;
            let mut selected = vec![0usize; k];
            for _ in iteration_range {
                if k > n / 2 {
                    pool.copy_from_slice(&pool_template);
                    for i in (0..k).rev() {
                        let j = i + uid_wrapper(0, n - 1 - i, &mut rng);
                        pool.swap(i, j);
                    }
                    selected.copy_from_slice(&pool[..k]);
                } else {
                    sample_k_small_reuse(n, k, &mut rng, &mut marks, &mut stamp, &mut selected);
                }

                let null_es = calc_gsea_stat_cumulative(stats, &selected, gsea_param, score_type);
                for ((tally, &size), &score) in
                    out.iter_mut().zip(pathway_sizes).zip(pathway_scores)
                {
                    tally.record(null_es[size - 1], score);
                }
            }
            out
        })
        .reduce(empty, |mut acc, rhs| {
            for (a, b) in acc.iter_mut().zip(&rhs) {
                a.merge(b);
            }
            acc
        })
}
