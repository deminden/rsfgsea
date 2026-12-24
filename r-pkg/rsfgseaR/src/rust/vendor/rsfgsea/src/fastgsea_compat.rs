//! Cumulative GSEA statistics and permutation nulls, ported from fgsea's C++.
//!
//! One draw of the largest set size gives the enrichment scores of every
//! smaller size as well, so all pathways share each permutation.

use crate::core::ScoreType;
use crate::rng_compat::{Mt19937Compat, combination, uid_wrapper};
use core::range::Range;
use rayon::prelude::*;
use std::collections::BTreeMap;

const EPS: f64 = 1e-13;

/// A point of the running-sum curve: positions passed and weight collected.
///
/// Positions are whole numbers far below 2^53, so `f64` keeps them exact.
#[derive(Clone, Copy, Default)]
struct Point {
    x: f64,
    y: f64,
}

impl Point {
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        Self {
            x: self.x + other.x,
            y: self.y + other.y,
        }
    }
}

/// Curve points under suffix additions, with square-root decomposition.
#[derive(Default)]
struct Curve {
    points: Vec<Point>,
    block_offsets: Vec<Point>,
    log_block: usize,
}

impl Curve {
    fn reset(&mut self, xs: impl ExactSizeIterator<Item = f64>) {
        let n = xs.len();
        self.log_block = 0;
        while 1usize << (2 * self.log_block) < n {
            self.log_block += 1;
        }
        self.points.clear();
        self.points.extend(xs.map(|x| Point { x, y: 0.0 }));
        self.block_offsets.clear();
        self.block_offsets
            .resize(((n - 1) >> self.log_block) + 1, Point::default());
    }

    /// Add `delta` to every point from `from` on.
    #[inline(always)]
    fn add_from(&mut self, from: usize, delta: Point) {
        let block = from >> self.log_block;
        let block_end = ((block + 1) << self.log_block).min(self.points.len());
        for point in &mut self.points[from..block_end] {
            *point = point.plus(delta);
        }
        for offset in &mut self.block_offsets[block + 1..] {
            *offset = offset.plus(delta);
        }
    }

    /// The point after `r` steps. The curve starts at the origin.
    #[inline(always)]
    fn at(&self, r: usize) -> Point {
        if r == 0 {
            return Point::default();
        }
        let r = r - 1;
        self.points[r].plus(self.block_offsets[r >> self.log_block])
    }
}

/// Enrichment scores of every prefix of a random draw, with reusable buffers.
#[derive(Default)]
struct CumulativeScorer {
    /// Selected positions with their place in the draw, sorted by position.
    order: Vec<(u32, u32)>,
    ranks: Vec<usize>,
    weights: Vec<f64>,
    curve: Curve,
    /// Previous point on the convex hull of each block.
    hull_prev: Vec<usize>,
    off_hull: Vec<bool>,
    block_summit: Vec<usize>,
    up: Vec<f64>,
    down: Vec<f64>,
}

impl CumulativeScorer {
    /// Score every prefix of `selected` (1-based positions in `stats`).
    fn score(
        &mut self,
        stats: &[f64],
        selected: &[usize],
        gsea_param: f64,
        score_type: ScoreType,
    ) -> &[f64] {
        self.order.clear();
        self.order
            .extend(selected.iter().zip(0..).map(|(&pos, i)| (pos as u32, i)));
        self.order.sort_unstable();
        self.set_weights(stats, selected, gsea_param);

        let mut up = std::mem::take(&mut self.up);
        let mut down = std::mem::take(&mut self.down);
        match score_type {
            ScoreType::Std => {
                self.peaks(stats.len(), false, &mut up);
                self.peaks(stats.len(), true, &mut down);
                for (up, &down) in up.iter_mut().zip(&down) {
                    if *up == down {
                        *up = 0.0;
                    } else if *up < down {
                        *up = -down;
                    }
                }
            }
            ScoreType::Pos => self.peaks(stats.len(), false, &mut up),
            ScoreType::Neg => {
                self.peaks(stats.len(), true, &mut up);
                up.iter_mut().for_each(|score| *score = -*score);
            }
        }
        self.up = up;
        self.down = down;
        &self.up
    }

    fn set_weights(&mut self, stats: &[f64], selected: &[usize], gsea_param: f64) {
        let magnitudes = selected.iter().map(|&pos| stats[pos - 1].abs());
        let stat_eps = magnitudes
            .clone()
            .filter(|&magnitude| magnitude > 0.0)
            .fold(1e-5_f64, f64::min)
            / 1024.0;
        self.weights.clear();
        if (gsea_param - 1.0).abs() < 1e-15 {
            self.weights.extend(magnitudes.map(|m| m.max(stat_eps)));
        } else {
            self.weights
                .extend(magnitudes.map(|m| m.max(stat_eps).powf(gsea_param)));
        }
    }

    /// Highest point above the diagonal for every prefix of the draw.
    ///
    /// Hits are added one by one while convex hulls per block keep track of
    /// the points that can still be the peak. `rev` walks the list backwards.
    fn peaks(&mut self, n: usize, rev: bool, out: &mut Vec<f64>) {
        let k = self.order.len();
        let Self {
            order,
            ranks,
            weights,
            curve,
            hull_prev,
            off_hull,
            block_summit,
            ..
        } = self;
        ranks.clear();
        ranks.resize(k, 0);
        if rev {
            for (rank, &(_, i)) in order.iter().rev().enumerate() {
                ranks[i as usize] = rank;
            }
        } else {
            for (rank, &(_, i)) in order.iter().enumerate() {
                ranks[i as usize] = rank;
            }
        }
        curve.reset((0..k + 1).map(|rank| {
            let steps = match rank {
                _ if rank == k => n,
                _ if rev => n + 1 - order[k - 1 - rank].0 as usize,
                _ => order[rank].0 as usize,
            };
            steps as f64
        }));

        let block_len = ((k + 1) as f64).sqrt() as usize;
        let block_end = |block: usize| ((block + 1) * block_len - 1).min(k + 1);
        hull_prev.clear();
        hull_prev.extend((0..k + 2).map(|i| i.saturating_sub(usize::from(i % block_len != 0))));
        off_hull.clear();
        off_hull.resize(k + 2, false);
        block_summit.clear();
        block_summit.extend((0..(k + 1) / block_len + 1).map(block_end));

        out.clear();
        let mut total_weight = 0.0;
        for (i, (&rank, &weight)) in ranks.iter().zip(weights.iter()).enumerate() {
            curve.add_from(rank, Point { x: -1.0, y: weight });
            total_weight += weight;

            // Rebuild the hull of the block that holds the new hit.
            let block = (rank + 1) / block_len;
            // Carry the last two hull points along instead of loading them again.
            let mut top = rank.max(block * block_len);
            let mut before = hull_prev[top];
            let (mut p_top, mut p_before) = (curve.at(top), curve.at(before));
            for c in rank + 1..=block_end(block) {
                let pc = curve.at(c);
                while before != top {
                    let turn = (p_top.x - p_before.x) * (pc.y - p_top.y)
                        - (p_top.y - p_before.y) * (pc.x - p_top.x);
                    if pc.y - p_before.y < EPS || turn <= 0.0 {
                        break;
                    }
                    off_hull[top] = true;
                    (top, p_top) = (before, p_before);
                    before = hull_prev[top];
                    p_before = curve.at(before);
                }
                hull_prev[c] = top;
                off_hull[top] = false;
                (before, p_before) = (top, p_top);
                (top, p_top) = (c, pc);
                if !off_hull[c] {
                    break;
                }
            }
            block_summit[block] = block_summit[block].max(top);

            let misses = (n - (i + 1)) as f64;
            let slope = misses / total_weight;
            let height = |at: usize| {
                let point = curve.at(at);
                point.y * slope - point.x
            };
            let mut peak: f64 = 0.0;
            for summit in block_summit.iter_mut() {
                let mut best = height(*summit);
                loop {
                    let next = hull_prev[*summit];
                    let candidate = height(next);
                    if candidate <= best {
                        break;
                    }
                    best = candidate;
                    *summit = next;
                }
                peak = peak.max(best);
            }
            out.push(peak / misses);
        }
    }
}

/// Null scores of one pathway, counted against its observed score and zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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
/// The random stream and the order of additions stay serial. Scoring the draws
/// and updating the tallies of different set sizes run in parallel.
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

    const BLOCK_ITERS: usize = 1024;
    let groups = grouped_score_indices(pathway_sizes);
    let mut group_tallies: Vec<Vec<NullTally>> = groups
        .iter()
        .map(|group| vec![NullTally::default(); group.pathway_indices.len()])
        .collect();
    let mut rng = Mt19937Compat::new(seed as u32);
    let mut draws: Vec<Vec<usize>> = Vec::with_capacity(BLOCK_ITERS);
    // One row per draw, one column per distinct set size.
    let mut scores = vec![0.0; BLOCK_ITERS.min(iterations) * groups.len()];
    let mut done = 0usize;
    while done < iterations {
        let block_iters = BLOCK_ITERS.min(iterations - done);
        draws.clear();
        draws.extend((0..block_iters).map(|_| combination(1, stats.len(), k, &mut rng)));
        let scores = &mut scores[..block_iters * groups.len()];
        scores
            .par_chunks_mut(groups.len())
            .zip(&draws)
            .with_min_len(16)
            .for_each_init(CumulativeScorer::default, |scorer, (row, draw)| {
                let null_es = scorer.score(stats, draw, gsea_param, score_type);
                for (value, group) in row.iter_mut().zip(&groups) {
                    *value = null_es[group.score_index];
                }
            });
        let scores = &*scores;
        group_tallies
            .par_iter_mut()
            .zip(&groups)
            .enumerate()
            .with_min_len(8)
            .for_each(|(column, (tallies, group))| {
                for &value in scores.iter().skip(column).step_by(groups.len()) {
                    for (tally, &pathway) in tallies.iter_mut().zip(&group.pathway_indices) {
                        tally.record(value, pathway_scores[pathway]);
                    }
                }
            });
        done += block_iters;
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
            let mut scorer = CumulativeScorer::default();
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

                let null_es = scorer.score(stats, &selected, gsea_param, score_type);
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
