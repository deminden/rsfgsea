//! Running-sum enrichment scores and leading edges.

use super::compat::{PythonIntSet, numpy_hit_score_sum};
use super::signature::BlitzSignature;
use std::ops::AddAssign;

pub(super) struct BlitzScoreScratch {
    pub(super) hit_scores: Vec<f64>,
    pub(super) leading_set: PythonIntSet,
}

impl BlitzScoreScratch {
    pub(super) fn new(_signature_len: usize) -> Self {
        Self {
            hit_scores: Vec::new(),
            leading_set: PythonIntSet::new(),
        }
    }
}

pub(super) struct EnrichmentExtrema {
    pub(super) es: f64,
    pub(super) peak_idx: usize,
    pub(super) rmax: usize,
    pub(super) max_value: f64,
    pub(super) rmin: usize,
    pub(super) min_value: f64,
}

#[cfg(test)]
#[derive(Clone)]
pub(super) struct HitMarker {
    pub(super) marks: Vec<u32>,
    pub(super) generation: u32,
}

#[cfg(test)]
impl HitMarker {
    pub(super) fn new(len: usize) -> Self {
        Self {
            marks: vec![0; len],
            generation: 1,
        }
    }

    pub(super) fn mark_hits(&mut self, hits: &[usize]) {
        self.next_generation();
        for &hit in hits {
            self.marks[hit] = self.generation;
        }
    }

    pub(super) fn contains(&self, idx: usize) -> bool {
        self.marks[idx] == self.generation
    }

    pub(super) fn next_generation(&mut self) {
        if self.generation == u32::MAX {
            self.marks.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }
}

pub(super) fn enrichment_score_for_indices(
    abs_scores: &[f64],
    hits: &[usize],
    sorted_hits: &[usize],
    scratch: &mut BlitzScoreScratch,
) -> EnrichmentExtrema {
    let number_hits = hits.len();
    let number_miss = abs_scores.len().saturating_sub(number_hits);
    scratch.hit_scores.clear();
    scratch
        .hit_scores
        .extend(hits.iter().map(|&idx| abs_scores[idx]));
    let sum_hit_scores = numpy_hit_score_sum(&scratch.hit_scores);
    let norm_hit = if sum_hit_scores == 0.0 {
        0.0
    } else {
        1.0 / sum_hit_scores
    };
    let norm_no_hit = if number_miss == 0 {
        0.0
    } else {
        1.0 / number_miss as f64
    };

    let mut csum = 0.0;
    let mut best_idx = 0usize;
    let mut best_value = 0.0;
    let mut best_abs = f64::NEG_INFINITY;
    let mut rmax = 0usize;
    let mut rmin = 0usize;
    let mut max_value = f64::NEG_INFINITY;
    let mut min_value = f64::INFINITY;
    let mut rank = 0usize;
    for &hit in sorted_hits {
        if rank < hit {
            advance_miss_gap_f64(
                &mut csum,
                rank,
                hit - rank,
                -norm_no_hit,
                &mut best_idx,
                &mut best_value,
                &mut best_abs,
                &mut rmax,
                &mut max_value,
                &mut rmin,
                &mut min_value,
            );
        }
        csum += abs_scores[hit] * norm_hit;
        if csum >= max_value {
            max_value = csum;
            rmax = hit;
        }
        if csum <= min_value {
            min_value = csum;
            rmin = hit;
        }
        let cur_abs = csum.abs();
        if cur_abs > best_abs {
            best_abs = cur_abs;
            best_idx = hit;
            best_value = csum;
        }
        rank = hit + 1;
    }
    if rank < abs_scores.len() {
        advance_miss_gap_f64(
            &mut csum,
            rank,
            abs_scores.len() - rank,
            -norm_no_hit,
            &mut best_idx,
            &mut best_value,
            &mut best_abs,
            &mut rmax,
            &mut max_value,
            &mut rmin,
            &mut min_value,
        );
    }
    EnrichmentExtrema {
        es: if abs_scores.is_empty() {
            0.0
        } else {
            best_value
        },
        peak_idx: best_idx,
        rmax,
        max_value,
        rmin,
        min_value,
    }
}

/// Sorts distinct hits, with reusable buffers.
#[derive(Default)]
pub(super) struct HitOrder {
    sorted: Vec<u32>,
    /// One bit per gene, all zero between calls.
    marks: Vec<u64>,
}

impl HitOrder {
    fn sort(&mut self, hits: &[u32], n: usize) -> &[u32] {
        let Self { sorted, marks } = self;
        sorted.clear();
        // Reading marks back takes one step per 64 genes.
        if hits.len() < 32 || hits.len() < n / 512 {
            sorted.extend_from_slice(hits);
            sorted.sort_unstable();
            return sorted;
        }
        marks.resize(n.div_ceil(64), 0);
        for &hit in hits {
            marks[hit as usize / 64] |= 1 << (hit % 64);
        }
        for (first, word) in (0..).step_by(64).zip(marks.iter_mut()) {
            let mut rest = std::mem::take(word);
            while rest != 0 {
                sorted.push(first + rest.trailing_zeros());
                rest &= rest - 1;
            }
        }
        sorted
    }
}

pub(super) fn enrichment_score_for_hits(
    abs_scores: &[f64],
    hits: &[u32],
    order: &mut HitOrder,
) -> f64 {
    let number_hits = hits.len();
    let number_miss = abs_scores.len().saturating_sub(number_hits);
    let mut sum_hit_scores = 0.0;
    for &idx in hits {
        sum_hit_scores += abs_scores[idx as usize];
    }
    if sum_hit_scores == 0.0 || number_miss == 0 {
        return 0.0;
    }
    let norm_hit = 1.0 / sum_hit_scores;
    let norm_no_hit = 1.0 / number_miss as f64;
    let mut csum = 0.0_f32;
    let mut best = 0.0_f32;
    let mut best_abs = f32::NEG_INFINITY;

    let mut rank = 0usize;
    for &hit in order.sort(hits, abs_scores.len()) {
        let hit = hit as usize;
        if rank < hit {
            csum = advance_miss_gap_f32(
                csum,
                hit - rank,
                (-norm_no_hit) as f32,
                &mut best,
                &mut best_abs,
            );
        }
        let increment = 1.0 * (abs_scores[hit] * norm_hit + norm_no_hit) - norm_no_hit;
        csum += increment as f32;
        let cur_abs = csum.abs();
        if cur_abs > best_abs {
            best_abs = cur_abs;
            best = csum;
        }
        rank = hit + 1;
    }
    if rank < abs_scores.len() {
        advance_miss_gap_f32(
            csum,
            abs_scores.len() - rank,
            (-norm_no_hit) as f32,
            &mut best,
            &mut best_abs,
        );
    }
    best as f64
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn advance_miss_gap_f64(
    csum: &mut f64,
    first_rank: usize,
    count: usize,
    increment: f64,
    best_idx: &mut usize,
    best_value: &mut f64,
    best_abs: &mut f64,
    rmax: &mut usize,
    max_value: &mut f64,
    rmin: &mut usize,
    min_value: &mut f64,
) {
    if count == 0 {
        return;
    }

    *csum += increment;
    let first_value = *csum;
    if first_value >= *max_value {
        *max_value = first_value;
        *rmax = first_rank;
    }
    let first_abs = first_value.abs();
    if first_abs > *best_abs {
        *best_abs = first_abs;
        *best_idx = first_rank;
        *best_value = first_value;
    }

    *csum = repeat_add(*csum, increment, count - 1);

    let last_value = *csum;
    let last_rank = first_rank + count - 1;
    if last_value <= *min_value {
        *min_value = last_value;
        *rmin = last_rank;
    }
    if count > 1 {
        let last_abs = last_value.abs();
        if last_abs > *best_abs {
            *best_abs = last_abs;
            *best_idx = last_rank;
            *best_value = last_value;
        }
    }
}

#[inline(always)]
pub(super) fn advance_miss_gap_f32(
    mut csum: f32,
    count: usize,
    increment: f32,
    best: &mut f32,
    best_abs: &mut f32,
) -> f32 {
    if count == 0 {
        return csum;
    }

    csum += increment;
    let first = csum;
    let first_abs = first.abs();
    if first_abs > *best_abs {
        *best_abs = first_abs;
        *best = first;
    }

    csum = repeat_add_f32(csum, increment, count - 1);

    if count > 1 {
        let last_abs = csum.abs();
        if last_abs > *best_abs {
            *best_abs = last_abs;
            *best = csum;
        }
    }
    csum
}

/// Add `increment` one step at a time: a single product would round differently.
#[inline(always)]
pub(super) fn repeat_add<T: Copy + AddAssign>(mut value: T, increment: T, count: usize) -> T {
    for _ in 0..count {
        value += increment;
    }
    value
}

/// The same bits as `count` additions of `increment`, one after another.
///
/// While the sum stays between two powers of two its spacing is constant, so
/// each addition rounds to the same step and many of them can be taken at once.
pub(super) fn repeat_add_f32(mut value: f32, increment: f32, mut count: usize) -> f32 {
    // Below this, adding is faster than working out the steps.
    const SHORT: usize = 24;
    const MIN_MANTISSA: f64 = (1_u32 << 23) as f64;
    while count > SHORT {
        // Exact in f64: scaling by a power of two, and integers below 2^24.
        let exponent = (value.to_bits() >> 23) & 0xff;
        if !(24..255).contains(&exponent) {
            break;
        }
        let spacing = f64::from(f32::from_bits((exponent - 23) << 23));
        let exact_step = f64::from(increment) / spacing;
        let step = exact_step.round();
        if (exact_step - step).abs() == 0.5 {
            // Ties round to even, so steps differ.
            break;
        }
        let mantissa = f64::from(value).abs() / spacing;
        let grows = (value > 0.0) == (increment > 0.0);
        let room = if grows {
            2.0 * MIN_MANTISSA - mantissa
        } else {
            mantissa - MIN_MANTISSA
        };
        // Stay one step clear of the power of two, where the spacing changes.
        let safe = (room / (step.abs() + 1.0)) as usize;
        let steps = safe.saturating_sub(1).min(count);
        if steps == 0 {
            value += increment;
            count -= 1;
        } else {
            value = (f64::from(value) + steps as f64 * step * spacing) as f32;
            count -= steps;
        }
    }
    repeat_add(value, increment, count)
}

#[cfg(test)]
pub(super) fn enrichment_score_for_hits_marker_reference(
    abs_scores: &[f64],
    hits: &[usize],
    marker: &mut HitMarker,
) -> f64 {
    marker.mark_hits(hits);
    let number_hits = hits.len();
    let number_miss = abs_scores.len().saturating_sub(number_hits);
    let sum_hit_scores = hits.iter().map(|&idx| abs_scores[idx]).sum::<f64>();
    if sum_hit_scores == 0.0 || number_miss == 0 {
        return 0.0;
    }
    let norm_hit = 1.0 / sum_hit_scores;
    let norm_no_hit = 1.0 / number_miss as f64;
    let mut csum = 0.0_f32;
    let mut best = 0.0_f32;
    let mut best_abs = f32::NEG_INFINITY;
    for (i, &abs_score) in abs_scores.iter().enumerate() {
        let hit_indicator = if marker.contains(i) { 1.0 } else { 0.0 };
        let increment = hit_indicator * (abs_score * norm_hit + norm_no_hit) - norm_no_hit;
        csum += increment as f32;
        let cur_abs = csum.abs();
        if cur_abs > best_abs {
            best_abs = cur_abs;
            best = csum;
        }
    }
    best as f64
}

#[allow(clippy::too_many_arguments)]
pub(super) fn leading_edge_blitz(
    signature: &BlitzSignature,
    hits: &PythonIntSet,
    rmax: usize,
    max_value: f64,
    rmin: usize,
    min_value: f64,
    _peak_idx: usize,
    scratch: &mut BlitzScoreScratch,
) -> Vec<String> {
    let running_len = signature.abs_scores.len();
    if running_len == 0 {
        return Vec::new();
    }
    let wanted = if max_value > min_value.abs() {
        0..rmax
    } else {
        rmin..running_len
    };
    // CPython walks the smaller operand, which decides the output order.
    let leading = &mut scratch.leading_set;
    leading.reset();
    if wanted.len() < hits.len() {
        for idx in wanted.filter(|idx| hits.contains(idx)) {
            leading.insert(idx);
        }
    } else {
        for &idx in hits.iter().filter(|idx| wanted.contains(idx)) {
            leading.insert(idx);
        }
    }
    leading
        .iter()
        .map(|&idx| signature.genes[idx].clone())
        .collect()
}
