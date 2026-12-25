//! Port of fgsea's EsRuler: multilevel splitting Monte Carlo for small p-values.

#![allow(clippy::needless_range_loop)]

use crate::rng_compat::{Mt19937Compat, UniformRange, combination, uid_wrapper};

pub fn beta_mean_log(a: usize, b: usize) -> f64 {
    if a > b {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for i in a..=b {
        s -= 1.0 / (i as f64);
    }
    s
}

/// A point of the running sum: `coef_ns / ns - coef_const / diff`.
///
/// `ns` is the summed rank of a gene set and `diff` the number of genes outside
/// it. Both must be positive for the value to exist. A set whose ranks are all
/// zero has no `ns` of its own: [`score_sample`] weights its genes equally and
/// stores the set size instead. fgsea's C++ keeps `ns = 0`, which compares
/// equal to every other score and leaves its sort without a valid order.
#[derive(Clone, Copy, Debug)]
pub struct Score {
    pub ns: i64,
    pub coef_ns: i64,
    pub diff: i64,
    pub coef_const: i64,
}

impl Score {
    /// The value times `diff`, as a numerator and a positive denominator.
    ///
    /// `ns = 0` never comes from a sample. Reading it as "no weight collected"
    /// keeps the order total for every score that can be written down.
    #[inline(always)]
    fn fraction(self) -> (i64, i64) {
        let ns = self.ns.max(1);
        (self.coef_ns * self.diff - ns * self.coef_const, ns)
    }

    pub fn max_ns() -> i64 {
        1_i64 << 30
    }
}

impl Ord for Score {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Every field stays below 2^31, so all products fit in 124 bits.
        let ((a, a_ns), (b, b_ns)) = (self.fraction(), other.fraction());
        let (a, b) = (
            i128::from(a) * i128::from(b_ns),
            i128::from(b) * i128::from(a_ns),
        );
        // Samples share `diff`. Only a score given as a number has another one.
        if self.diff == other.diff {
            a.cmp(&b)
        } else {
            (a * i128::from(other.diff)).cmp(&(b * i128::from(self.diff)))
        }
    }
}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Equal values are equal, even when their fields differ, as for 1/2 and 2/4.
impl PartialEq for Score {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Score {}

/// A scored sample. The hash of its genes orders samples with equal scores,
/// like C++'s `std::pair<score_t, hash_t>`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Gsea {
    pub score: Score,
    pub hash: u64,
}

/// Score the peak above zero of a sample, and tell whether its enrichment
/// score, the largest deviation in either direction, is non-negative.
///
/// If all ranks of the sample are zero, its genes count equally. This is the
/// limit of equal weights going to zero. The observed score
/// (`calculate_es_fgsea`) and the simple permutations follow the same rule.
fn score_sample(ranks: &[i64], sample: &[u32]) -> (Score, bool) {
    let ns: i64 = sample.iter().map(|&pos| ranks[pos as usize]).sum();
    if ns == 0 {
        score_walk(ranks.len(), sample, sample.len() as i64, |_| 1)
    } else {
        score_walk(ranks.len(), sample, ns, |pos| ranks[pos as usize])
    }
}

#[inline(always)]
fn score_walk(n: usize, sample: &[u32], ns: i64, weight: impl Fn(u32) -> i64) -> (Score, bool) {
    let diff = (n - sample.len()) as i64;
    let mut peak = Score {
        ns,
        coef_ns: 0,
        diff,
        coef_const: 0,
    };
    // Every prefix shares `ns` and `diff`, so its integer numerator
    // `coef_ns * diff - ns * coef_const` orders the scores exactly.
    let mut highest = 0_i64;
    let mut deviation = 0_i64;
    let mut coef_ns = 0_i64;
    for (i, &pos) in sample.iter().enumerate() {
        let misses = i64::from(pos) - i as i64;
        let before = coef_ns * diff - ns * misses;
        coef_ns += weight(pos);
        let running = coef_ns * diff - ns * misses;
        for value in [before, running] {
            if value.abs() > deviation.abs() {
                deviation = value;
            }
        }
        if running > highest {
            highest = running;
            peak.coef_ns = coef_ns;
            peak.coef_const = misses;
        }
    }
    (peak, deviation >= 0)
}

/// The test `score > bound` (or `>=`) for scores that share `ns` and `diff`.
///
/// Comparing two scores needs products of four integers. With `ns` and `diff`
/// fixed, all of it but `coef_ns * diff - ns * coef_const` folds into one
/// integer limit, so each further score costs two multiplications.
#[derive(Clone, Copy)]
struct BoundTest {
    ns: i64,
    diff: i64,
    limit: i64,
}

impl BoundTest {
    /// `prepare()` scales ranks to a sum near 2^30, so with fewer than 2^31
    /// genes every product here fits in an `i64`.
    #[inline(always)]
    fn new(ns: i64, diff: i64, bound: Score, strictly: bool) -> Self {
        debug_assert!(ns > 0 && bound.coef_ns >= 0);
        debug_assert!(diff > 0 && diff == bound.diff);
        debug_assert!(ns < 1 << 31 && diff < 1 << 31 && bound.ns < 1 << 31);
        // Not a debug assertion, as it also saves the checks of the divisions.
        assert!(bound.ns > 0, "a bound without weight has no value");
        let (bound_ns, bound_coef) = (bound.ns as u64, bound.coef_ns as u64);
        let scaled = (ns * diff) as u64;
        let rest = scaled % bound_ns * bound_coef;
        let floor = (scaled / bound_ns * bound_coef + rest / bound_ns) as i64;
        let on_bound_passes = !strictly && rest.is_multiple_of(bound_ns);
        let limit = floor - i64::from(on_bound_passes) - ns * bound.coef_const;
        Self { ns, diff, limit }
    }

    #[inline(always)]
    fn passes(self, coef_ns: i64, coef_const: i64) -> bool {
        coef_ns * self.diff - self.ns * coef_const > self.limit
    }
}

#[derive(Clone, Debug)]
struct Level {
    low_scores: Vec<(Gsea, bool)>,
    high_scores: Vec<(Gsea, bool)>,
    bound: Gsea,
}

/// Where each chunk of a sorted sample ends, shared by all samples of a level.
#[derive(Clone, Debug, Default)]
struct ChunkLayout {
    /// First position after each chunk.
    ends: Vec<u32>,
    /// Chunk of every position.
    chunk_of: Vec<u16>,
}

impl ChunkLayout {
    fn new(ends: Vec<u32>) -> Self {
        let mut chunk_of = Vec::with_capacity(ends.last().map_or(0, |&end| end as usize));
        for (chunk, &end) in ends.iter().enumerate() {
            // Equal medians leave chunks empty, so `end` may be behind already.
            chunk_of.resize(chunk_of.len().max(end as usize), chunk as u16);
        }
        Self { ends, chunk_of }
    }
}

/// A position whose prefix scored above the bound before.
///
/// Its prefix is updated with every swap and usually still passes, which
/// settles a proposal without a scan.
#[derive(Clone, Copy, Debug)]
struct Witness {
    pos: u32,
    coef_ns: i64,
    coef_const: i64,
}

impl Witness {
    /// Stands for no witness. So many misses keep it below any bound.
    const NONE: Self = Self {
        pos: EMPTY,
        coef_ns: 0,
        coef_const: 1 << 31,
    };

    /// Follow a swap. Written without branches, as their outcome is random.
    #[inline(always)]
    fn swap(&mut self, removed: (u32, i64), added: (u32, i64)) {
        let loses = i64::from(removed.0 < self.pos);
        let gains = i64::from(added.0 < self.pos);
        self.coef_const += loses - gains;
        self.coef_ns += (added.1 & -gains) - (removed.1 & -loses);
    }
}

/// Fills the slots behind a chunk. Larger than every position.
const EMPTY: u32 = u32::MAX;

/// Positions handled at once when a chunk is searched or shifts.
const SHIFT_LANES: usize = 16;

/// One sample, split into chunks so that a swap touches few positions.
///
/// Chunk `c` holds `lens[c]` sorted positions from `c * stride` on, followed by
/// at least `SHIFT_LANES` slots of `EMPTY`. Searches and shifts work on whole
/// blocks, so a typical chunk takes one step whatever its length.
#[derive(Clone, Debug)]
struct SampleChunks {
    stride: usize,
    positions: Vec<u32>,
    lens: Vec<usize>,
    sums: Vec<i64>,
    /// Sum of the ranks of all positions.
    ns: i64,
    hash: u64,
    witness: Witness,
}

impl SampleChunks {
    fn new(sample: &[u32], layout: &ChunkLayout, ranks: &[i64], hashes: &[u64]) -> Self {
        let n_chunks = layout.ends.len();
        let mut lens = vec![0usize; n_chunks];
        for &pos in sample {
            lens[layout.chunk_of[pos as usize] as usize] += 1;
        }
        // Leave room for growth. `insert` widens every chunk when one is full.
        let stride = lens.iter().copied().max().unwrap_or(0) + 3 * SHIFT_LANES;
        let mut chunks = Self {
            stride,
            positions: vec![EMPTY; stride * n_chunks],
            lens,
            sums: vec![0; n_chunks],
            ns: 0,
            hash: 0,
            witness: Witness::NONE,
        };
        let mut rest = sample;
        for c in 0..n_chunks {
            let (chunk, tail) = rest.split_at(chunks.lens[c]);
            chunks.positions[c * stride..][..chunk.len()].copy_from_slice(chunk);
            rest = tail;
            for &pos in chunk {
                chunks.sums[c] += ranks[pos as usize];
                chunks.hash ^= hashes[pos as usize];
            }
            chunks.ns += chunks.sums[c];
        }
        chunks
    }

    #[inline(always)]
    fn chunk(&self, c: usize) -> &[u32] {
        &self.positions[c * self.stride..][..self.lens[c]]
    }

    fn write_sample(&self, sample: &mut Vec<u32>) {
        sample.clear();
        for c in 0..self.lens.len() {
            sample.extend_from_slice(self.chunk(c));
        }
    }

    /// Chunk and offset of the `index`-th smallest position.
    #[inline(always)]
    fn locate(&self, index: usize) -> (usize, usize) {
        // Visit every chunk: the place to stop is random, so a branch on it
        // costs more than the few extra additions.
        let (mut c, mut first, mut end) = (0, 0, 0);
        for &len in &self.lens {
            end += len;
            let behind = end <= index;
            c += usize::from(behind);
            first = if behind { end } else { first };
        }
        (c, index - first)
    }

    /// Number of positions below `pos` in chunk `c`.
    #[inline(always)]
    fn count_below(&self, c: usize, pos: u32) -> usize {
        let slots = &self.positions[c * self.stride..][..self.stride];
        let mut below = 0;
        let mut at = 0;
        loop {
            let block: &[u32; SHIFT_LANES] = slots[at..].first_chunk().unwrap();
            below += block.iter().map(|&x| u32::from(x < pos)).sum::<u32>();
            at += SHIFT_LANES;
            if at >= self.lens[c] {
                return below as usize;
            }
        }
    }

    #[inline(always)]
    fn remove(&mut self, c: usize, offset: usize) {
        let len = self.lens[c];
        let slots = &mut self.positions[c * self.stride..][..self.stride];
        let mut at = offset;
        loop {
            let block: [u32; SHIFT_LANES] = *slots[at + 1..].first_chunk().unwrap();
            *slots[at..].first_chunk_mut().unwrap() = block;
            at += SHIFT_LANES;
            if at >= len {
                break;
            }
        }
        self.lens[c] = len - 1;
    }

    #[inline(always)]
    fn insert(&mut self, c: usize, offset: usize, pos: u32) {
        if self.lens[c] + 2 * SHIFT_LANES >= self.stride {
            self.widen();
        }
        let len = self.lens[c];
        let slots = &mut self.positions[c * self.stride..][..self.stride];
        let mut at = offset;
        let mut block: [u32; SHIFT_LANES] = *slots[at..].first_chunk().unwrap();
        loop {
            // Read the next block before this one lands on its first slot.
            let next: [u32; SHIFT_LANES] = *slots[at + SHIFT_LANES..].first_chunk().unwrap();
            *slots[at + 1..].first_chunk_mut().unwrap() = block;
            block = next;
            at += SHIFT_LANES;
            if at >= len {
                break;
            }
        }
        slots[offset] = pos;
        self.lens[c] = len + 1;
    }

    /// Search for the first prefix that passes, skipping chunks that cannot.
    #[inline(always)]
    fn find_witness(
        &self,
        layout: &ChunkLayout,
        ranks: &[i64],
        above_bound: BoundTest,
    ) -> Option<Witness> {
        let mut coef_const = 0_i64;
        let mut coef_ns = 0_i64;
        let mut next = 0_i64;
        for (c, (&end, &sum)) in layout.ends.iter().zip(&self.sums).enumerate() {
            let end = i64::from(end);
            // Even with all its hits up front the chunk may stay below.
            if !above_bound.passes(coef_ns + sum, coef_const) {
                coef_ns += sum;
                coef_const += end - next - self.lens[c] as i64;
                next = end;
                continue;
            }
            for &pos in self.chunk(c) {
                coef_ns += ranks[pos as usize];
                coef_const += i64::from(pos) - next;
                if above_bound.passes(coef_ns, coef_const) {
                    return Some(Witness {
                        pos,
                        coef_ns,
                        coef_const,
                    });
                }
                next = i64::from(pos) + 1;
            }
            coef_const += end - next;
            next = end;
        }
        None
    }

    /// Search a sample whose ranks are all zero for a prefix that passes.
    ///
    /// Its genes count equally, as in [`score_sample`], so the stored sums are
    /// of no use here. The witness still records them: zero up to any position.
    #[cold]
    fn find_unweighted(&self, diff: i64, bound: Score, strictly: bool) -> Option<Witness> {
        let k = self.lens.iter().sum::<usize>() as i64;
        let above_bound = BoundTest::new(k, diff, bound, strictly);
        let positions = (0..self.lens.len()).flat_map(|c| self.chunk(c));
        for (hits, &pos) in (0..).zip(positions) {
            let misses = i64::from(pos) - hits;
            if above_bound.passes(hits + 1, misses) {
                return Some(Witness {
                    pos,
                    coef_ns: 0,
                    coef_const: misses,
                });
            }
        }
        None
    }

    #[cold]
    fn widen(&mut self) {
        let stride = self.stride * 2;
        let mut positions = vec![EMPTY; stride * self.lens.len()];
        for c in 0..self.lens.len() {
            positions[c * stride..][..self.lens[c]].copy_from_slice(self.chunk(c));
        }
        self.stride = stride;
        self.positions = positions;
    }

    /// Apply a swap to the running totals.
    #[inline(always)]
    fn retotal(&mut self, from: (usize, i64, u64), to: (usize, i64, u64)) {
        self.sums[from.0] -= from.1;
        self.sums[to.0] += to.1;
        self.ns += to.1 - from.1;
        self.hash ^= from.2 ^ to.2;
    }
}

#[derive(Clone, Debug)]
pub struct EsRulerCompat {
    ranks: Vec<i64>,
    gene_hashes: Vec<u64>,
    sample_size: usize,
    pathway_size: usize,
    moves_scale: f64,
    current_samples: Vec<Vec<u32>>,
    levels: Vec<Level>,
}

impl EsRulerCompat {
    pub fn new(ranks: Vec<i64>, sample_size: usize, pathway_size: usize, moves_scale: f64) -> Self {
        Self {
            gene_hashes: vec![0; ranks.len()],
            ranks,
            sample_size,
            pathway_size,
            moves_scale,
            current_samples: vec![Vec::new(); sample_size],
            levels: Vec::new(),
        }
    }

    fn calc_hash(&self, sample: &[u32]) -> u64 {
        let mut res = 0_u64;
        for &i in sample {
            res ^= self.gene_hashes[i as usize];
        }
        res
    }

    fn resample_genesets(&mut self, rng: &mut Mt19937Compat) {
        let mut stats: Vec<(Gsea, bool, usize)> = Vec::with_capacity(self.sample_size);
        for (sample_id, sample) in self.current_samples.iter().enumerate() {
            let (score, is_positive) = score_sample(&self.ranks, sample);
            let hash = self.calc_hash(sample);
            stats.push((Gsea { score, hash }, is_positive, sample_id));
        }
        stats.sort();

        let central_value = stats[self.sample_size / 2].0;
        let mut start_from = 0usize;
        for (i, s) in stats.iter().enumerate() {
            if s.0 >= central_value {
                start_from = i;
                break;
            }
        }

        if start_from == 0 {
            while start_from < self.sample_size && stats[start_from].0 == stats[0].0 {
                start_from += 1;
            }
        }

        if start_from == self.sample_size {
            return;
        }

        let scores = |stats: &[(Gsea, bool, usize)]| stats.iter().map(|s| (s.0, s.1)).collect();
        self.levels.push(Level {
            low_scores: scores(&stats[..start_from]),
            high_scores: scores(&stats[start_from..]),
            bound: stats[start_from - 1].0,
        });

        // Replace the low samples by copies of random high ones.
        let mut old = std::mem::take(&mut self.current_samples);
        for low in 0..start_from {
            let high = uid_wrapper(0, self.sample_size - start_from - 1, rng) + start_from;
            let mut copy = std::mem::take(&mut old[stats[low].2]);
            copy.clone_from(&old[stats[high].2]);
            self.current_samples.push(copy);
        }
        for s in &stats[start_from..] {
            self.current_samples.push(std::mem::take(&mut old[s.2]));
        }
    }

    pub fn extend(&mut self, es_double: f64, seed: u64, eps: f64) {
        let mut rng = Mt19937Compat::new(seed as u32);
        let n = self.ranks.len();
        let k = self.pathway_size;

        for i in 0..n {
            self.gene_hashes[i] = rng.next_u32() as u64;
        }

        for sample_id in 0..self.sample_size {
            let mut s = combination(0, self.ranks.len() - 1, self.pathway_size, &mut rng);
            s.sort_unstable();
            self.current_samples[sample_id] = s.into_iter().map(|pos| pos as u32).collect();
        }

        self.resample_genesets(&mut rng);

        let n_chunks = ((k as f64).sqrt() as usize).max(1);

        let need_es = Score {
            ns: Score::max_ns(),
            coef_ns: (Score::max_ns() as f64 * es_double) as i64,
            diff: 1,
            coef_const: 0,
        };

        let mut adj_log_pval = 0.0;

        while self
            .levels
            .last()
            .map(|l| l.bound.score < need_es)
            .unwrap_or(false)
        {
            let high_len = self.levels.last().unwrap().high_scores.len() + 1;
            adj_log_pval += beta_mean_log(high_len, self.sample_size);
            if eps != 0.0 && adj_log_pval < eps.ln() {
                break;
            }

            // Chunks end at the median position of evenly spaced sample members.
            let mut ends = vec![n as u32; n_chunks];
            let mut median_buf = vec![0u32; self.sample_size];
            let mut member = 0;
            for (i, end) in ends[..n_chunks - 1].iter_mut().enumerate() {
                member += (k + i) / n_chunks;
                for (slot, sample) in median_buf.iter_mut().zip(&self.current_samples) {
                    *slot = sample[member];
                }
                *end = *median_buf.select_nth_unstable(self.sample_size / 2).1;
            }
            let layout = ChunkLayout::new(ends);
            let mut samples_chunks: Vec<SampleChunks> = self
                .current_samples
                .iter()
                .map(|sample| SampleChunks::new(sample, &layout, &self.ranks, &self.gene_hashes))
                .collect();
            let bound = self.levels.last().unwrap().bound;

            let mut n_iterations = 0;
            let mut n_accepted = 0;
            let need_accepted =
                (self.moves_scale * self.sample_size as f64 * self.pathway_size as f64 / 2.0)
                    as i32;

            while n_accepted < need_accepted {
                for chunks in &mut samples_chunks {
                    n_accepted += self.perturbate(&layout, chunks, bound, &mut rng);
                }
                n_iterations += 1;
            }

            for _ in 0..n_iterations {
                for chunks in &mut samples_chunks {
                    self.perturbate(&layout, chunks, bound, &mut rng);
                }
            }

            for (sample, chunks) in self.current_samples.iter_mut().zip(&samples_chunks) {
                chunks.write_sample(sample);
            }

            let last_size = self.levels.len();
            self.resample_genesets(&mut rng);
            if last_size == self.levels.len() {
                break;
            }
        }
    }

    /// Tail probability of `es_double` on the ruler.
    pub fn get_pvalue(&self, es_double: f64, sign: bool) -> f64 {
        if self.levels.is_empty() {
            return f64::NAN;
        }

        let es_score = Score {
            ns: Score::max_ns(),
            coef_ns: (Score::max_ns() as f64 * es_double) as i64,
            diff: 1,
            coef_const: 0,
        };
        let es = Gsea {
            score: es_score,
            hash: 0,
        };

        let mut adj_log_pval = 0.0;

        for lvl in &self.levels {
            if es <= lvl.bound {
                let mut cnt_last = 0usize;
                let mut cnt_positive = 0usize;
                for &(_, is_positive) in &lvl.high_scores {
                    cnt_last += 1;
                    cnt_positive += is_positive as usize;
                }
                for &(x, is_positive) in &lvl.low_scores {
                    if x >= es {
                        cnt_last += 1;
                        cnt_positive += is_positive as usize;
                    }
                }

                let numerator = if sign { cnt_last } else { cnt_positive };
                if numerator == 0 {
                    adj_log_pval += beta_mean_log(1, self.sample_size);
                    return adj_log_pval.exp().clamp(0.0, 1.0);
                }

                adj_log_pval += beta_mean_log(numerator, self.sample_size);
                return adj_log_pval.exp().clamp(0.0, 1.0);
            }

            let nhigh = lvl.high_scores.len() + 1;
            adj_log_pval += beta_mean_log(nhigh, self.sample_size);
        }

        let last = self.levels.last().unwrap();
        let mut cnt_last = 0usize;
        let mut cnt_positive = 0usize;
        for &(x, is_positive) in &last.high_scores {
            if x >= es {
                cnt_last += 1;
                cnt_positive += is_positive as usize;
            }
        }

        let numerator = if sign { cnt_last } else { cnt_positive };
        if numerator == 0 {
            adj_log_pval += beta_mean_log(1, last.high_scores.len());
            return adj_log_pval.exp().clamp(0.0, 1.0);
        }

        adj_log_pval += beta_mean_log(numerator, last.high_scores.len());
        adj_log_pval.exp().clamp(0.0, 1.0)
    }

    /// Propose `max(k / 10, 1)` swaps and return how many were accepted.
    ///
    /// A swap is accepted when the sample still scores above `bound`.
    fn perturbate(
        &self,
        layout: &ChunkLayout,
        sample: &mut SampleChunks,
        bound: Gsea,
        rng: &mut Mt19937Compat,
    ) -> i32 {
        let n = self.ranks.len();
        let k = self.pathway_size;
        let need_iters = ((k as f64 * 0.1) as i32).max(1);
        let nk_diff = (n - k) as i64;
        let ranks = self.ranks.as_slice();

        let members = UniformRange::new(0, k - 1);
        let positions = UniformRange::new(0, n - 1);

        let mut moves = 0_i32;
        for _ in 0..need_iters {
            let old_ind = members.draw(rng);
            let (old_chunk, old_offset) = sample.locate(old_ind);
            let old_pos = sample.chunk(old_chunk)[old_offset];

            let new_pos = positions.draw(rng) as u32;
            let new_chunk = layout.chunk_of[new_pos as usize] as usize;
            let mut new_offset = sample.count_below(new_chunk, new_pos);
            if sample.positions[new_chunk * sample.stride + new_offset] == new_pos {
                moves += i32::from(new_pos == old_pos);
                continue;
            }

            sample.remove(old_chunk, old_offset);
            if old_chunk == new_chunk && old_offset < new_offset {
                new_offset -= 1;
            }
            sample.insert(new_chunk, new_offset, new_pos);

            let (old_rank, new_rank) = (ranks[old_pos as usize], ranks[new_pos as usize]);
            let old_part = (old_chunk, old_rank, self.gene_hashes[old_pos as usize]);
            let new_part = (new_chunk, new_rank, self.gene_hashes[new_pos as usize]);
            sample.retotal(old_part, new_part);

            if sample.witness.pos == old_pos {
                sample.witness = Witness::NONE;
            }
            let witness = &mut sample.witness;
            witness.swap((old_pos, old_rank), (new_pos, new_rank));

            let strictly = sample.hash <= bound.hash;
            let found = if sample.ns == 0 {
                sample.find_unweighted(nk_diff, bound.score, strictly)
            } else {
                let above_bound = BoundTest::new(sample.ns, nk_diff, bound.score, strictly);
                if above_bound.passes(sample.witness.coef_ns, sample.witness.coef_const) {
                    moves += 1;
                    continue;
                }
                sample.find_witness(layout, ranks, above_bound)
            };

            if let Some(found) = found {
                sample.witness = found;
                moves += 1;
                continue;
            }

            // Below the bound: undo the swap.
            sample.remove(new_chunk, new_offset);
            sample.insert(old_chunk, old_offset, old_pos);
            sample.retotal(new_part, old_part);
            let witness = &mut sample.witness;
            witness.swap((new_pos, new_rank), (old_pos, old_rank));
        }

        moves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    /// Rank profiles with ties and zeros, so that some sets sum to zero.
    fn zero_heavy_ranks(n: usize, rng: &mut Mt19937Compat) -> Vec<i64> {
        let zero_share = 2 + rng.next_u32() % 7;
        (0..n)
            .map(|_| {
                let zero = rng.next_u32() % 10 < zero_share;
                if zero {
                    0
                } else {
                    i64::from(rng.next_u32() % 4 + 1)
                }
            })
            .collect()
    }

    fn random_sample(n: usize, k: usize, rng: &mut Mt19937Compat) -> Vec<u32> {
        let mut sample: Vec<u32> = combination(0, n - 1, k, rng)
            .into_iter()
            .map(|pos| pos as u32)
            .collect();
        sample.sort_unstable();
        sample
    }

    /// Every set of `k` positions out of `n`.
    fn all_sets(n: u32, k: usize) -> Vec<Vec<u32>> {
        let mut sets = vec![Vec::new()];
        for _ in 0..k {
            sets = sets
                .into_iter()
                .flat_map(|set: Vec<u32>| {
                    let first = set.last().map_or(0, |&last| last + 1);
                    (first..n).map(move |pos| [set.as_slice(), &[pos]].concat())
                })
                .collect();
        }
        sets
    }

    /// Check that `items` are totally ordered, equal values included.
    fn assert_total_order<T: Ord + Copy + std::fmt::Debug>(items: &[T]) {
        for &a in items {
            assert_eq!(a.cmp(&a), Ordering::Equal);
            for &b in items {
                assert_eq!(a.cmp(&b), b.cmp(&a).reverse(), "{a:?} {b:?}");
                assert_eq!(a == b, a.cmp(&b).is_eq());
                for &c in items {
                    if a <= b && b <= c {
                        assert!(a <= c, "{a:?} {b:?} {c:?}");
                    }
                    if a == b && b == c {
                        assert_eq!(a, c);
                    }
                    if a == b {
                        assert_eq!(a.cmp(&c), b.cmp(&c), "{a:?} {b:?} {c:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn scores_are_totally_ordered() {
        let mut scores = Vec::new();
        for ns in 0..4 {
            for coef_ns in 0..=ns {
                for diff in 1..4 {
                    for coef_const in 0..=diff {
                        scores.push(Score {
                            ns,
                            coef_ns,
                            diff,
                            coef_const,
                        });
                    }
                }
            }
        }
        assert_total_order(&scores);
    }

    #[test]
    fn large_scores_are_totally_ordered() {
        let mut rng = Mt19937Compat::new(3);
        let mut near_limit = || i64::from(rng.next_u32() % 3) + (1 << 31) - 4;
        let scores: Vec<Score> = (0..60)
            .map(|_| {
                let (ns, diff) = (near_limit(), near_limit());
                Score {
                    ns,
                    coef_ns: near_limit().min(ns),
                    diff,
                    coef_const: near_limit().min(diff),
                }
            })
            .collect();
        assert_total_order(&scores);
    }

    #[test]
    fn sampled_scores_are_totally_ordered() {
        let mut rng = Mt19937Compat::new(21);
        let mut zero_sums = 0;
        for _ in 0..40 {
            let n = 12 + rng.next_u32() as usize % 30;
            let k = 1 + rng.next_u32() as usize % 5;
            let ranks = zero_heavy_ranks(n, &mut rng);
            let samples: Vec<Gsea> = (0..40)
                .map(|_| {
                    let sample = random_sample(n, k, &mut rng);
                    zero_sums += usize::from(sample.iter().all(|&pos| ranks[pos as usize] == 0));
                    Gsea {
                        score: score_sample(&ranks, &sample).0,
                        hash: u64::from(rng.next_u32() % 3),
                    }
                })
                .collect();
            assert_total_order(&samples);
        }
        assert!(zero_sums > 100);
    }

    #[test]
    fn zero_sum_sets_score_like_equal_ranks() {
        let zeros = vec![0; 9];
        let equal = vec![7; 9];
        for set in all_sets(9, 4) {
            assert_eq!(score_sample(&zeros, &set), score_sample(&equal, &set));
        }
    }

    /// The same proposals judged by scoring every sample from scratch.
    fn perturbate_reference(
        ruler: &EsRulerCompat,
        sample: &mut Vec<u32>,
        bound: Gsea,
        rng: &mut Mt19937Compat,
    ) -> i32 {
        let k = ruler.pathway_size;
        let members = UniformRange::new(0, k - 1);
        let positions = UniformRange::new(0, ruler.ranks.len() - 1);
        let mut moves = 0;
        for _ in 0..((k as f64 * 0.1) as i32).max(1) {
            let old = members.draw(rng);
            let new_pos = positions.draw(rng) as u32;
            if sample.contains(&new_pos) {
                moves += i32::from(sample[old] == new_pos);
                continue;
            }
            let mut proposal = sample.clone();
            proposal[old] = new_pos;
            proposal.sort_unstable();
            let scored = Gsea {
                score: score_sample(&ruler.ranks, &proposal).0,
                hash: ruler.calc_hash(&proposal),
            };
            if scored > bound {
                *sample = proposal;
                moves += 1;
            }
        }
        moves
    }

    #[test]
    fn chunked_proposals_match_scoring_from_scratch() {
        let mut rng = Mt19937Compat::new(5);
        let (mut zero_sums, mut rejected) = (0, 0);
        for round in 0..300 {
            let n = 30 + rng.next_u32() as usize % 60;
            let k = 1 + rng.next_u32() as usize % 25;
            let ranks = zero_heavy_ranks(n, &mut rng);
            let mut ruler = EsRulerCompat::new(ranks, 1, k, 1.0);
            for hash in &mut ruler.gene_hashes {
                *hash = u64::from(rng.next_u32());
            }
            let score = |sample: &[u32]| Gsea {
                score: score_sample(&ruler.ranks, sample).0,
                hash: ruler.calc_hash(sample),
            };
            let a = random_sample(n, k, &mut rng);
            let b = random_sample(n, k, &mut rng);
            let (bound, mut expected) = if score(&a) < score(&b) {
                (score(&a), b)
            } else {
                (score(&b), a)
            };
            let layout = ChunkLayout::new(vec![n as u32 / 3, n as u32 / 2, n as u32]);
            let mut chunks =
                SampleChunks::new(&expected, &layout, &ruler.ranks, &ruler.gene_hashes);
            let mut draws = Mt19937Compat::new(round);
            let mut reference_draws = Mt19937Compat::new(round);
            for _ in 0..60 {
                let moves = ruler.perturbate(&layout, &mut chunks, bound, &mut draws);
                let expected_moves =
                    perturbate_reference(&ruler, &mut expected, bound, &mut reference_draws);
                assert_eq!(moves, expected_moves);
                let mut sample = Vec::new();
                chunks.write_sample(&mut sample);
                assert_eq!(sample, expected);
                zero_sums += usize::from(chunks.ns == 0);
                rejected += usize::from(moves == 0);
            }
        }
        assert!(zero_sums > 500 && rejected > 500, "{zero_sums} {rejected}");
    }

    #[test]
    fn small_p_values_match_enumeration() {
        let profiles: [&[i64]; 5] = [
            &[9, 8, 6, 5, 4, 3, 2, 2, 1, 1, 1, 1, 1],
            &[5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0],
            &[4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4],
            &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ];
        let k = 4;
        let sets = all_sets(13, k);
        for ranks in profiles {
            let scored: Vec<(Score, bool)> =
                sets.iter().map(|set| score_sample(ranks, set)).collect();
            let mut targets: Vec<Score> = scored.iter().map(|&(score, _)| score).collect();
            targets.sort();
            targets.dedup();
            let rulers: Vec<EsRulerCompat> = (0..12)
                .map(|seed| {
                    let mut ruler = EsRulerCompat::new(ranks.to_vec(), 501, k, 1.0);
                    ruler.extend(1.0, seed, 0.0);
                    ruler
                })
                .collect();
            for target in targets.into_iter().skip(1).step_by(5) {
                let (numerator, unit) = target.fraction();
                let es = numerator as f64 / unit as f64 / target.diff as f64;
                for one_sided in [true, false] {
                    let hits = scored
                        .iter()
                        .filter(|&&(score, positive)| score >= target && (one_sided || positive))
                        .count();
                    if hits == 0 {
                        continue;
                    }
                    let exact = (hits as f64 / sets.len() as f64).ln();
                    let estimate = rulers
                        .iter()
                        .map(|ruler| ruler.get_pvalue(es, one_sided).ln())
                        .sum::<f64>()
                        / rulers.len() as f64;
                    assert!(
                        (estimate - exact).abs() < 0.12,
                        "{ranks:?} es {es}: {} instead of {}",
                        estimate.exp(),
                        exact.exp()
                    );
                }
            }
        }
    }

    #[test]
    fn sample_chunks_match_a_sorted_vector() {
        let n = 400;
        let ranks = vec![1_i64; n];
        let hashes = vec![0_u64; n];
        let layout = ChunkLayout::new(vec![100, 100, 250, n as u32]);
        let mut rng = Mt19937Compat::new(11);
        for start_len in [0, 1, 40] {
            let mut expected: Vec<u32> = (0..start_len).map(|i| i * 9).collect();
            let mut chunks = SampleChunks::new(&expected, &layout, &ranks, &hashes);
            for step in 0..5_000 {
                // Grow for a while, then shrink, so chunks widen and empty.
                let grow = step % 1_000 < 600;
                let pos = rng.next_u32() % n as u32;
                match expected.binary_search(&pos) {
                    Err(at) if grow => {
                        let c = layout.chunk_of[pos as usize] as usize;
                        let offset = chunks.count_below(c, pos);
                        chunks.insert(c, offset, pos);
                        expected.insert(at, pos);
                    }
                    Ok(at) if !grow => {
                        let (c, offset) = chunks.locate(at);
                        chunks.remove(c, offset);
                        expected.remove(at);
                    }
                    _ => {}
                }
                let mut sample = Vec::new();
                chunks.write_sample(&mut sample);
                assert_eq!(sample, expected);
            }
        }
    }

    #[test]
    fn bound_test_agrees_with_score_comparison() {
        let mut rng = Mt19937Compat::new(7);
        let mut draw = |max: u32| (rng.next_u32() % max) as i64;
        let mut ties = 0;
        for round in 0..200_000 {
            // Small ranges make ties common, large ones reach the size limits.
            let max = if round % 2 == 0 { 6 } else { 1 << 30 };
            let score = |ns: i64, coef: i64, diff: i64, gaps: i64| Score {
                ns: ns + 1,
                coef_ns: coef.min(ns + 1),
                diff,
                coef_const: gaps.min(diff),
            };
            let bound = score(draw(max), draw(max), draw(max) + 1, draw(max));
            let probe = score(draw(max), draw(max), bound.diff, draw(max));
            for strictly in [true, false] {
                let passes = BoundTest::new(probe.ns, probe.diff, bound, strictly)
                    .passes(probe.coef_ns, probe.coef_const);
                let expected = if strictly {
                    probe > bound
                } else {
                    probe >= bound
                };
                assert_eq!(passes, expected, "{probe:?} {bound:?} {strictly}");
            }
            ties += usize::from(probe == bound);
        }
        assert!(ties > 1000);
    }
}
