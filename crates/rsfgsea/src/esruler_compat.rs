//! Port of fgsea's EsRuler: multilevel splitting Monte Carlo for small p-values.

#![allow(clippy::needless_range_loop)]

use crate::rng_compat::{Mt19937Compat, combination, uid_wrapper};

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Score {
    pub ns: i64,
    pub coef_ns: i64,
    pub diff: i64,
    pub coef_const: i64,
}

impl Score {
    pub fn numerator(self) -> i128 {
        self.coef_ns as i128 * self.diff as i128 - self.coef_const as i128 * self.ns as i128
    }

    pub fn compare_raw(self, other: Self) -> i128 {
        // Try the common small-value case in i64, then fall back to the exact
        // i128 formula used for large or adversarial values.
        let s_ns = self.ns;
        let s_cns = self.coef_ns;
        let s_diff = self.diff;
        let s_cc = self.coef_const;
        let o_ns = other.ns;
        let o_cns = other.coef_ns;
        let o_cc = other.coef_const;

        let fast = (|| {
            let delta_cc = o_cc.checked_sub(s_cc)?;
            let t1 = s_cns.checked_mul(s_diff)?;
            let t2 = s_ns.checked_mul(delta_cc)?;
            let p1 = t1.checked_add(t2)?;
            let q1 = s_ns.checked_mul(s_diff)?;
            let t3 = p1.checked_mul(o_ns)?;
            let t4 = o_cns.checked_mul(q1)?;
            t3.checked_sub(t4)
        })();

        if let Some(res) = fast {
            return res as i128;
        }

        // Slow path: i128 arithmetic for large inputs
        let s_ns = s_ns as i128;
        let s_cns = s_cns as i128;
        let s_diff = s_diff as i128;
        let s_cc = s_cc as i128;
        let o_ns = o_ns as i128;
        let o_cns = o_cns as i128;
        let o_cc = o_cc as i128;
        let p1 = s_cns * s_diff + s_ns * (o_cc - s_cc);
        let q1 = s_ns * s_diff;
        let p2 = o_cns;
        let q2 = o_ns;
        p1 * q2 - p2 * q1
    }

    pub fn lt_cpp(self, other: Self) -> bool {
        self.compare_raw(other) < 0
    }

    pub fn max_ns() -> i64 {
        1_i64 << 30
    }

    pub fn abs(self) -> Self {
        if self >= -self { self } else { -self }
    }
}

impl std::ops::Neg for Score {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self {
            ns: self.ns,
            coef_ns: -self.coef_ns,
            diff: self.diff,
            coef_const: -self.coef_const,
        }
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.compare_raw(*other).cmp(&0)
    }
}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gsea {
    pub score: Score,
    pub hash: u64,
}

impl Gsea {
    // Match std::pair<score_t, hash_t> comparison semantics from C++:
    // a < b iff (a.score < b.score) || (!(b.score < a.score) && a.hash < b.hash)
    pub fn lt_cpp(self, other: Self) -> bool {
        if self.score.lt_cpp(other.score) {
            true
        } else if other.score.lt_cpp(self.score) {
            false
        } else {
            self.hash < other.hash
        }
    }

    pub fn ge_cpp(self, other: Self) -> bool {
        !self.lt_cpp(other)
    }

    pub fn le_cpp(self, other: Self) -> bool {
        !other.lt_cpp(self)
    }

    pub fn cmp_cpp(self, other: Self) -> std::cmp::Ordering {
        if self.lt_cpp(other) {
            std::cmp::Ordering::Less
        } else if other.lt_cpp(self) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }
}

pub fn calc_es(ranks: &[i64], p: &[u32], ns_opt: Option<i64>) -> Score {
    let n = ranks.len() as i64;
    let k = p.len() as i64;
    let ns = ns_opt.unwrap_or_else(|| p.iter().map(|&pos| ranks[pos as usize]).sum());

    let mut res = Score {
        ns,
        coef_ns: 0,
        diff: n - k,
        coef_const: 0,
    };
    let mut cur = res;
    let mut last = -1_i64;

    for &pos_u in p {
        let pos = pos_u as i64;
        cur.coef_const += pos - last - 1;
        if res.abs() < cur.abs() {
            res = cur;
        }
        cur.coef_ns += ranks[pos_u as usize];
        if res.abs() < cur.abs() {
            res = cur;
        }
        last = pos;
    }

    res
}

pub fn calc_positive_es(ranks: &[i64], p: &[u32], ns_opt: Option<i64>) -> Score {
    let n = ranks.len() as i64;
    let k = p.len() as i64;
    let ns = ns_opt.unwrap_or_else(|| p.iter().map(|&pos| ranks[pos as usize]).sum());

    let mut res = Score {
        ns,
        coef_ns: 0,
        diff: n - k,
        coef_const: 0,
    };
    let mut cur = res;
    let mut last = -1_i64;

    for &pos_u in p {
        let pos = pos_u as i64;
        cur.coef_ns += ranks[pos_u as usize];
        cur.coef_const += pos - last - 1;
        if cur > res {
            res = cur;
        }
        last = pos;
    }

    res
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
        debug_assert!(ns >= 0 && bound.ns >= 0 && bound.coef_ns >= 0);
        debug_assert!(ns < 1 << 31 && diff < 1 << 31 && bound.ns < 1 << 31);
        let limit = if bound.ns == 0 {
            // Every score compares equal to a bound without weight.
            if strictly { i64::MAX } else { i64::MIN }
        } else {
            let (bound_ns, bound_coef) = (bound.ns as u64, bound.coef_ns as u64);
            let scaled = (ns * diff) as u64;
            let rest = scaled % bound_ns * bound_coef;
            let floor = (scaled / bound_ns * bound_coef + rest / bound_ns) as i64;
            let on_bound_passes = !strictly && rest.is_multiple_of(bound_ns);
            floor - i64::from(on_bound_passes) - ns * bound.coef_const
        };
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

/// One sample, split into chunks so that a swap touches few positions.
///
/// Chunk `c` holds `lens[c]` sorted positions from `c * capacity` on.
#[derive(Clone, Debug)]
struct SampleChunks {
    capacity: usize,
    positions: Vec<u32>,
    lens: Vec<usize>,
    sums: Vec<i64>,
    /// Sum of the ranks of all positions.
    ns: i64,
    hash: u64,
}

impl SampleChunks {
    fn new(sample: &[u32], layout: &ChunkLayout, ranks: &[i64], hashes: &[u64]) -> Self {
        let n_chunks = layout.ends.len();
        let mut lens = vec![0usize; n_chunks];
        for &pos in sample {
            lens[layout.chunk_of[pos as usize] as usize] += 1;
        }
        // Leave room for growth. `insert` widens every chunk when one is full.
        let capacity = lens.iter().copied().max().unwrap_or(0) + 8;
        let mut chunks = Self {
            capacity,
            positions: vec![0; capacity * n_chunks],
            lens,
            sums: vec![0; n_chunks],
            ns: 0,
            hash: 0,
        };
        let mut rest = sample;
        for c in 0..n_chunks {
            let (chunk, tail) = rest.split_at(chunks.lens[c]);
            chunks.positions[c * capacity..][..chunk.len()].copy_from_slice(chunk);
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
        &self.positions[c * self.capacity..][..self.lens[c]]
    }

    fn write_sample(&self, sample: &mut Vec<u32>) {
        sample.clear();
        for c in 0..self.lens.len() {
            sample.extend_from_slice(self.chunk(c));
        }
    }

    /// Chunk and offset of the `index`-th smallest position.
    #[inline(always)]
    fn locate(&self, mut index: usize) -> (usize, usize) {
        let mut c = 0;
        while index >= self.lens[c] {
            index -= self.lens[c];
            c += 1;
        }
        (c, index)
    }

    #[inline(always)]
    fn remove(&mut self, c: usize, offset: usize) {
        let len = self.lens[c];
        let slots = &mut self.positions[c * self.capacity..][..len];
        slots.copy_within(offset + 1.., offset);
        self.lens[c] = len - 1;
    }

    #[inline(always)]
    fn insert(&mut self, c: usize, offset: usize, pos: u32) {
        if self.lens[c] == self.capacity {
            self.widen();
        }
        let len = self.lens[c];
        let slots = &mut self.positions[c * self.capacity..][..=len];
        slots.copy_within(offset..len, offset + 1);
        slots[offset] = pos;
        self.lens[c] = len + 1;
    }

    #[cold]
    fn widen(&mut self) {
        let capacity = self.capacity * 2;
        let mut positions = vec![0; capacity * self.lens.len()];
        for c in 0..self.lens.len() {
            positions[c * capacity..][..self.lens[c]].copy_from_slice(self.chunk(c));
        }
        self.capacity = capacity;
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
        for sample_id in 0..self.sample_size {
            let sample_es_pos =
                calc_positive_es(&self.ranks, &self.current_samples[sample_id], None);
            let sample_hash = self.calc_hash(&self.current_samples[sample_id]);
            // Match fgsea C++ exactly: positivity flag comes from calcES().getNumerator() >= 0.
            let sample_es = calc_es(&self.ranks, &self.current_samples[sample_id], None);
            let sample_is_positive = sample_es.numerator() >= 0;
            stats.push((
                Gsea {
                    score: sample_es_pos,
                    hash: sample_hash,
                },
                sample_is_positive,
                sample_id,
            ));
        }
        stats.sort_by(|a, b| {
            a.0.cmp_cpp(b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let central_value = stats[self.sample_size / 2].0;
        let mut start_from = 0usize;
        for (i, s) in stats.iter().enumerate() {
            if s.0.ge_cpp(central_value) {
                start_from = i;
                break;
            }
        }

        if start_from == 0 {
            while start_from < self.sample_size
                && stats[start_from].0.cmp_cpp(stats[0].0) == std::cmp::Ordering::Equal
            {
                start_from += 1;
            }
        }

        if start_from == self.sample_size {
            return;
        }

        let mut level = Level {
            low_scores: Vec::new(),
            high_scores: Vec::new(),
            bound: stats[start_from - 1].0,
        };

        for s in stats.iter().take(start_from) {
            level.low_scores.push((s.0, s.1));
        }
        for s in stats.iter().skip(start_from) {
            level.high_scores.push((s.0, s.1));
        }
        self.levels.push(level);

        let mut new_sets: Vec<Vec<u32>> = Vec::with_capacity(self.sample_size);
        for _ in 0..start_from {
            let ind = uid_wrapper(0, self.sample_size - start_from - 1, rng) + start_from;
            new_sets.push(self.current_samples[stats[ind].2].clone());
        }
        for s in stats.iter().skip(start_from) {
            new_sets.push(self.current_samples[s.2].clone());
        }

        self.current_samples = new_sets;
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
            if es.le_cpp(lvl.bound) {
                let mut cnt_last = 0usize;
                let mut cnt_positive = 0usize;
                for &(_, is_positive) in &lvl.high_scores {
                    cnt_last += 1;
                    cnt_positive += is_positive as usize;
                }
                for &(x, is_positive) in &lvl.low_scores {
                    if x.ge_cpp(es) {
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
            if x.ge_cpp(es) {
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

        // A position whose prefix scored above the bound before. Its prefix
        // is updated with every swap and usually still passes.
        struct Witness {
            pos: u32,
            coef_ns: i64,
            coef_const: i64,
        }
        impl Witness {
            #[inline(always)]
            fn swap(&mut self, removed: (u32, i64), added: (u32, i64)) {
                if removed.0 < self.pos {
                    self.coef_const += 1;
                    self.coef_ns -= removed.1;
                }
                if added.0 < self.pos {
                    self.coef_const -= 1;
                    self.coef_ns += added.1;
                }
            }
        }
        let mut witness: Option<Witness> = None;

        let mut moves = 0_i32;
        for _ in 0..need_iters {
            let old_ind = uid_wrapper(0, k - 1, rng);
            let (old_chunk, old_offset) = sample.locate(old_ind);
            let old_pos = sample.chunk(old_chunk)[old_offset];

            let new_pos = uid_wrapper(0, n - 1, rng) as u32;
            let new_chunk = layout.chunk_of[new_pos as usize] as usize;
            let chunk = sample.chunk(new_chunk);
            let mut new_offset = chunk.iter().map(|&pos| usize::from(pos < new_pos)).sum();
            if chunk.get(new_offset) == Some(&new_pos) {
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

            witness = witness.filter(|w| w.pos != old_pos);
            if let Some(w) = &mut witness {
                w.swap((old_pos, old_rank), (new_pos, new_rank));
            }

            let strictly = sample.hash <= bound.hash;
            let above_bound = BoundTest::new(sample.ns, nk_diff, bound.score, strictly);
            if let Some(w) = &witness
                && above_bound.passes(w.coef_ns, w.coef_const)
            {
                moves += 1;
                continue;
            }

            let mut coef_const = 0_i64;
            let mut coef_ns = 0_i64;
            let mut next = 0_i64;
            let mut found = None;
            for (c, (&end, &sum)) in layout.ends.iter().zip(&sample.sums).enumerate() {
                let end = i64::from(end);
                // Even with all its hits up front the chunk may stay below.
                if !above_bound.passes(coef_ns + sum, coef_const) {
                    coef_ns += sum;
                    coef_const += end - next - sample.lens[c] as i64;
                    next = end;
                    continue;
                }
                for &pos in sample.chunk(c) {
                    coef_ns += ranks[pos as usize];
                    coef_const += i64::from(pos) - next;
                    if above_bound.passes(coef_ns, coef_const) {
                        found = Some(Witness {
                            pos,
                            coef_ns,
                            coef_const,
                        });
                        break;
                    }
                    next = i64::from(pos) + 1;
                }
                if found.is_some() {
                    break;
                }
                coef_const += end - next;
                next = end;
            }

            if found.is_some() {
                witness = found;
                moves += 1;
                continue;
            }

            // Below the bound: undo the swap.
            sample.remove(new_chunk, new_offset);
            sample.insert(old_chunk, old_offset, old_pos);
            sample.retotal(new_part, old_part);
            witness = witness.filter(|w| w.pos != new_pos);
            if let Some(w) = &mut witness {
                w.swap((new_pos, new_rank), (old_pos, old_rank));
            }
        }

        moves
    }
}

#[cfg(test)]
mod compare_raw_tests {
    use super::{BoundTest, Score};
    use crate::rng_compat::Mt19937Compat;

    fn compare_raw_reference(a: Score, b: Score) -> i128 {
        let p1 = a.coef_ns as i128 * a.diff as i128
            + a.ns as i128 * (b.coef_const as i128 - a.coef_const as i128);
        let q1 = a.ns as i128 * a.diff as i128;
        let p2 = b.coef_ns as i128;
        let q2 = b.ns as i128;
        p1 * q2 - p2 * q1
    }

    fn compare_raw_i64_reference(a: Score, b: Score) -> Option<i64> {
        let delta_cc = b.coef_const.checked_sub(a.coef_const)?;
        let t1 = a.coef_ns.checked_mul(a.diff)?;
        let t2 = a.ns.checked_mul(delta_cc)?;
        let p1 = t1.checked_add(t2)?;
        let q1 = a.ns.checked_mul(a.diff)?;
        let t3 = p1.checked_mul(b.ns)?;
        let t4 = b.coef_ns.checked_mul(q1)?;
        t3.checked_sub(t4)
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
                ns,
                coef_ns: coef.min(ns),
                diff,
                coef_const: gaps.min(diff),
            };
            let bound = score(draw(max), draw(max), draw(max) + 1, draw(max));
            let probe = score(draw(max), draw(max), bound.diff, draw(max));
            for strictly in [true, false] {
                let passes = BoundTest::new(probe.ns, probe.diff, bound, strictly)
                    .passes(probe.coef_ns, probe.coef_const);
                let expected = if strictly {
                    probe.compare_raw(bound) > 0
                } else {
                    probe.compare_raw(bound) >= 0
                };
                assert_eq!(passes, expected, "{probe:?} {bound:?} {strictly}");
            }
            ties += usize::from(probe.compare_raw(bound) == 0);
        }
        assert!(ties > 1000);
    }

    #[test]
    fn compare_raw_fast_path_small_values() {
        let a = Score {
            ns: 100,
            coef_ns: 50,
            diff: 90,
            coef_const: 10,
        };
        let b = Score {
            ns: 101,
            coef_ns: 49,
            diff: 89,
            coef_const: 11,
        };
        let diff = a.compare_raw(b);
        assert_eq!(
            compare_raw_i64_reference(a, b),
            Some(compare_raw_reference(a, b) as i64)
        );
        assert_eq!(diff, compare_raw_reference(a, b));
    }

    #[test]
    fn compare_raw_i64_overflow_falls_back_to_i128() {
        // Construct two Score values whose intermediate products in compare_raw
        // exceed i64::MAX, forcing the i128 slow path.  With fields near 1e9 the
        // product p1*q2 is on the order of 1e27, well above 2^63 ~ 9e18.
        let a = Score {
            ns: 1_000_000_000,
            coef_ns: 999_999_999,
            diff: 1_000_000_000,
            coef_const: 500_000_000,
        };
        let b = Score {
            ns: 1_000_000_001,
            coef_ns: 999_999_998,
            diff: 1_000_000_000,
            coef_const: 500_000_001,
        };

        let diff = a.compare_raw(b);
        assert_eq!(compare_raw_i64_reference(a, b), None);
        assert_eq!(diff, compare_raw_reference(a, b));
    }

    #[test]
    fn compare_raw_subtraction_overflow_falls_back() {
        // o_cc - s_cc would underflow i64, so the fast path must bail out.
        let a = Score {
            ns: 100,
            coef_ns: 50,
            diff: 90,
            coef_const: i64::MAX - 10,
        };
        let b = Score {
            ns: 101,
            coef_ns: 49,
            diff: 89,
            coef_const: i64::MIN + 10,
        };

        assert_eq!(compare_raw_i64_reference(a, b), None);
        assert_eq!(a.compare_raw(b), compare_raw_reference(a, b));
    }

    #[test]
    fn numerator_uses_i128_for_large_values() {
        let score = Score {
            ns: 1_000_000_001,
            coef_ns: 999_999_999,
            diff: 1_000_000_000,
            coef_const: 1,
        };

        assert_eq!(
            score.numerator(),
            999_999_999_i128 * 1_000_000_000_i128 - 1_000_000_001_i128
        );
    }
}
