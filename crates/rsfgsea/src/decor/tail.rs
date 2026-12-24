//! Multilevel and adaptive estimates of small decor p-values.

use super::DecorWorking;
use super::score::calculate_es_decor_prechecked;
use crate::algo_support::multilevel_error;
use crate::core::ScoreType;
use crate::esruler_compat::beta_mean_log;
use crate::rng_compat::{Mt19937Compat, UniformRange, combination, uid_wrapper};

pub(super) const DECOR_MULTILEVEL_MAX_LEVELS: usize = 256;

pub(super) const DECOR_MULTILEVEL_MIX_SCALE: usize = 2;

#[inline]
pub(super) fn decor_pathway_seed(seed: u64, pathway_idx: usize) -> u32 {
    let mut x = seed ^ ((pathway_idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let mixed = (x as u32) ^ ((x >> 32) as u32);
    if mixed == 0 { 1 } else { mixed }
}

pub(super) fn sanitize_positive_threshold(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

pub(super) fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some((values[mid - 1] + values[mid]) / 2.0)
    } else {
        Some(values[mid])
    }
}

pub(super) fn sample_sd(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var = values
        .iter()
        .map(|value| {
            let delta = value - mean;
            delta * delta
        })
        .sum::<f64>()
        / (values.len() - 1) as f64;
    Some(var.sqrt())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecorTailReliabilityOptions {
    pub pvalue_threshold: f64,
    pub log2err_threshold: f64,
    pub first_sample_size: usize,
    pub first_seeds: usize,
    pub final_sample_size: usize,
    pub final_seeds: usize,
    pub max_log10_range: f64,
}

impl DecorTailReliabilityOptions {
    pub fn adaptive_default() -> Self {
        Self {
            pvalue_threshold: 1e-4,
            log2err_threshold: 0.75,
            first_sample_size: 401,
            first_seeds: 3,
            final_sample_size: 801,
            final_seeds: 5,
            max_log10_range: 0.25,
        }
    }

    pub(super) fn normalized(self, base_sample_size: usize) -> Self {
        let base_sample_size = base_sample_size.max(3);
        let first_sample_size = self.first_sample_size.max(base_sample_size).max(3);
        let final_sample_size = self.final_sample_size.max(first_sample_size).max(3);
        Self {
            pvalue_threshold: sanitize_positive_threshold(self.pvalue_threshold, 1e-4),
            log2err_threshold: sanitize_positive_threshold(self.log2err_threshold, 0.75),
            first_sample_size,
            first_seeds: self.first_seeds.max(1),
            final_sample_size,
            final_seeds: self.final_seeds.max(self.first_seeds).max(1),
            max_log10_range: sanitize_positive_threshold(self.max_log10_range, 0.25),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct DecorTailSample {
    pub(super) hits: Vec<usize>,
    pub(super) score: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DecorMultilevelTail {
    pub(super) p_tail: f64,
}

#[derive(Clone, Debug)]
pub(super) struct DecorAdaptiveTailResult {
    pub(super) p_value: f64,
    pub(super) log2err: Option<f64>,
}

/// Scores hit positions against one tail of the observed score.
///
/// Gives the same bits as [`calculate_es_decor_prechecked`], but keeps the
/// running sums so the divisions can be done several at a time.
///
/// [`calculate_es_decor_prechecked`]: super::score::calculate_es_decor_prechecked
struct TailScorer<'a> {
    stats_abs: &'a [f64],
    penalty: &'a [f64],
    score_type: ScoreType,
    positive_tail: bool,
    /// Weight of each hit and the running sum after it.
    steps: Vec<(f64, f64)>,
}

impl<'a> TailScorer<'a> {
    fn new(
        stats_abs: &'a [f64],
        penalty: &'a [f64],
        score_type: ScoreType,
        positive_tail: bool,
    ) -> Self {
        Self {
            stats_abs,
            penalty,
            score_type,
            positive_tail,
            steps: vec![(0.0, 0.0); penalty.len()],
        }
    }

    fn score(&mut self, hits: &[usize]) -> f64 {
        const LANES: usize = 4;
        let m = hits.len();
        let mut sum = 0.0_f64;
        for ((step, &hit), &penalty) in self.steps.iter_mut().zip(hits).zip(self.penalty) {
            let weight = self.stats_abs[hit] * penalty;
            sum += weight;
            *step = (weight, sum);
        }
        let denom = (self.stats_abs.len() - m) as f64;
        if sum == 0.0 {
            let (es, _) = calculate_es_decor_prechecked(
                self.stats_abs,
                hits,
                self.penalty,
                self.stats_abs.len(),
                self.score_type,
            );
            return if self.positive_tail { es } else { -es };
        }

        let extremes = |i: usize, (weight, running): (f64, f64), hit: usize| {
            let top = running / sum - (hit - i) as f64 / denom;
            (top, top - weight / sum)
        };
        let mut max_p = [f64::NEG_INFINITY; LANES];
        let mut min_p = [f64::INFINITY; LANES];
        let (step_blocks, step_rest) = self.steps.as_chunks::<LANES>();
        let (hit_blocks, hit_rest) = hits.as_chunks::<LANES>();
        for (block, (steps, hits)) in step_blocks.iter().zip(hit_blocks).enumerate() {
            for lane in 0..LANES {
                let (top, bottom) = extremes(block * LANES + lane, steps[lane], hits[lane]);
                max_p[lane] = if top > max_p[lane] { top } else { max_p[lane] };
                min_p[lane] = if bottom < min_p[lane] {
                    bottom
                } else {
                    min_p[lane]
                };
            }
        }
        for (lane, (&step, &hit)) in step_rest.iter().zip(hit_rest).enumerate() {
            let (top, bottom) = extremes(m - step_rest.len() + lane, step, hit);
            max_p[lane] = max_p[lane].max(top);
            min_p[lane] = min_p[lane].min(bottom);
        }
        let max_p = max_p.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let min_p = min_p.into_iter().fold(f64::INFINITY, f64::min);

        let es = match self.score_type {
            ScoreType::Std if max_p == -min_p => 0.0,
            ScoreType::Std if max_p > -min_p => max_p,
            ScoreType::Std => min_p,
            ScoreType::Pos => max_p,
            ScoreType::Neg => min_p,
        };
        if self.positive_tail { es } else { -es }
    }
}

fn decor_random_tail_sample(scorer: &mut TailScorer, rng: &mut Mt19937Compat) -> DecorTailSample {
    let mut hits = combination(0, scorer.stats_abs.len() - 1, scorer.penalty.len(), rng);
    hits.sort_unstable();
    let score = scorer.score(&hits);
    DecorTailSample { hits, score }
}

/// Replace the hit in `slot` by `value` and keep the hits sorted.
///
/// `insert_at` is where `value` belongs in the current hits. Returns its slot.
#[inline]
fn move_sorted_hit(hits: &mut [usize], slot: usize, insert_at: usize, value: usize) -> usize {
    let target = if insert_at > slot {
        hits.copy_within(slot + 1..insert_at, slot);
        insert_at - 1
    } else {
        hits.copy_within(insert_at..slot, insert_at + 1);
        insert_at
    };
    hits[target] = value;
    target
}

fn decor_mix_tail_sample(
    sample: &mut DecorTailSample,
    bound: f64,
    scorer: &mut TailScorer,
    rng: &mut Mt19937Compat,
) {
    let n_total = scorer.stats_abs.len();
    let k = sample.hits.len();
    if k == 0 || k >= n_total {
        return;
    }

    let target_accepts = (k / DECOR_MULTILEVEL_MIX_SCALE).max(1);
    let max_attempts = target_accepts.saturating_mul(k.max(8)).saturating_mul(16);
    let mut accepts = 0usize;
    let mut attempts = 0usize;
    let slots = UniformRange::new(0, k - 1);
    let positions = UniformRange::new(0, n_total - 1);
    while accepts < target_accepts && attempts < max_attempts {
        attempts += 1;
        let old_slot = slots.draw(rng);
        let old_value = sample.hits[old_slot];
        let new_value = positions.draw(rng);
        let insert_at = match sample.hits.binary_search(&new_value) {
            Ok(_) if new_value != old_value => continue,
            Ok(slot) | Err(slot) => slot,
        };

        let new_slot = move_sorted_hit(&mut sample.hits, old_slot, insert_at, new_value);
        let score = scorer.score(&sample.hits);
        if score >= bound {
            sample.score = score;
            accepts += 1;
        } else {
            let insert_at = old_slot + usize::from(new_slot < old_slot);
            move_sorted_hit(&mut sample.hits, new_slot, insert_at, old_value);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_decor_multilevel_tail(
    stats_abs: &[f64],
    penalty: &[f64],
    n_total: usize,
    observed_es: f64,
    score_type: ScoreType,
    sample_size: usize,
    seed: u64,
    eps: f64,
) -> Option<DecorMultilevelTail> {
    let k = penalty.len();
    if k == 0 || n_total == 0 {
        return Some(DecorMultilevelTail { p_tail: 1.0 });
    }
    if k >= n_total {
        return Some(DecorMultilevelTail { p_tail: 1.0 });
    }

    let target = observed_es.abs();
    if target <= 0.0 || !target.is_finite() {
        return Some(DecorMultilevelTail { p_tail: 1.0 });
    }

    let sample_size = sample_size.max(3);
    let positive_tail = observed_es >= 0.0;
    let eps_ln = (eps > 0.0).then(|| eps.ln());
    let mut rng = Mt19937Compat::new(seed as u32);
    let mut scorer = TailScorer::new(stats_abs, penalty, score_type, positive_tail);
    let mut samples = (0..sample_size)
        .map(|_| decor_random_tail_sample(&mut scorer, &mut rng))
        .collect::<Vec<_>>();

    let mut adj_log_pval = 0.0_f64;
    let mut last_bound = f64::NEG_INFINITY;
    for _ in 0..DECOR_MULTILEVEL_MAX_LEVELS {
        samples.sort_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let central_score = samples[sample_size / 2].score;
        if !central_score.is_finite() {
            return None;
        }

        if central_score >= target {
            let numerator = samples
                .iter()
                .filter(|sample| sample.score >= target)
                .count();
            if numerator == 0 {
                return None;
            }
            adj_log_pval += beta_mean_log(numerator, sample_size);
            return Some(DecorMultilevelTail {
                p_tail: adj_log_pval.exp().clamp(0.0, 1.0),
            });
        }

        let mut start_from = samples.partition_point(|sample| sample.score < central_score);
        if start_from == 0 {
            while start_from < sample_size && samples[start_from].score == samples[0].score {
                start_from += 1;
            }
        }
        if start_from == 0 || start_from == sample_size {
            return None;
        }

        let bound = samples[start_from - 1].score;
        if bound <= last_bound {
            return None;
        }
        last_bound = bound;

        let high_count = sample_size - start_from;
        adj_log_pval += beta_mean_log(high_count + 1, sample_size);
        if let Some(eps_ln) = eps_ln
            && adj_log_pval < eps_ln
        {
            return Some(DecorMultilevelTail {
                p_tail: adj_log_pval.exp().clamp(0.0, 1.0),
            });
        }

        let high_samples = samples[start_from..].to_vec();
        let high_last = high_samples.len() - 1;
        samples.clear();
        samples.reserve(sample_size);
        for _ in 0..sample_size {
            let source = uid_wrapper(0, high_last, &mut rng);
            let mut sample = high_samples[source].clone();
            decor_mix_tail_sample(&mut sample, bound, &mut scorer, &mut rng);
            samples.push(sample);
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decor_tail_replicates(
    stats_abs: &[f64],
    penalty: &[f64],
    n_total: usize,
    observed_es: f64,
    score_type: ScoreType,
    sample_size: usize,
    base_seed: u64,
    work_idx: usize,
    tier_salt: usize,
    n_seeds: usize,
    denom_prob: f64,
    eps_tail: f64,
) -> Vec<f64> {
    (0..n_seeds)
        .filter_map(|rep| {
            let seed = decor_pathway_seed(
                base_seed,
                work_idx
                    .wrapping_add(tier_salt)
                    .wrapping_add(rep.wrapping_mul(131_071)),
            ) as u64;
            let estimate = run_decor_multilevel_tail(
                stats_abs,
                penalty,
                n_total,
                observed_es,
                score_type,
                sample_size,
                seed,
                eps_tail,
            )?;
            if denom_prob <= 0.0 || !estimate.p_tail.is_finite() {
                return None;
            }
            let refined = (estimate.p_tail / denom_prob).min(1.0);
            (refined.is_finite() && refined > 0.0).then_some(refined)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn summarize_adaptive_tail_values(
    mut values: Vec<f64>,
    sample_size: usize,
    eps: f64,
) -> Option<(DecorAdaptiveTailResult, f64)> {
    values.retain(|value| value.is_finite() && *value > 0.0);
    let mut median_values = values.clone();
    let median = median_f64(&mut median_values)?;
    let p_value = median.max(eps).min(1.0);
    let neglog_values = values
        .iter()
        .map(|value| -value.log10())
        .collect::<Vec<_>>();
    let range_log10 = neglog_values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - neglog_values.iter().copied().fold(f64::INFINITY, f64::min);
    let log2_values = values.iter().map(|value| value.log2()).collect::<Vec<_>>();
    let empirical_log2err = sample_sd(&log2_values);
    let model_log2err = (p_value > eps).then_some(multilevel_error(p_value, sample_size));
    let log2err = match (model_log2err, empirical_log2err) {
        (Some(model), Some(empirical)) => Some(model.max(empirical)),
        (Some(model), None) => Some(model),
        (None, Some(empirical)) => Some(empirical),
        (None, None) => None,
    };
    Some((DecorAdaptiveTailResult { p_value, log2err }, range_log10))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_decor_adaptive_tail(
    stats_abs: &[f64],
    work: &DecorWorking,
    n_total: usize,
    score_type: ScoreType,
    base_seed: u64,
    work_idx: usize,
    denom_prob: f64,
    eps: f64,
    options: DecorTailReliabilityOptions,
) -> Option<DecorAdaptiveTailResult> {
    if denom_prob <= 0.0 || !work.p_value.is_finite() {
        return None;
    }
    let eps_tail = eps * denom_prob;
    let first_values = decor_tail_replicates(
        stats_abs,
        &work.penalty,
        n_total,
        work.es,
        score_type,
        options.first_sample_size,
        base_seed,
        work_idx,
        2_000_003,
        options.first_seeds,
        denom_prob,
        eps_tail,
    );
    let (first_result, first_range) =
        summarize_adaptive_tail_values(first_values, options.first_sample_size, eps)?;
    if first_range <= options.max_log10_range
        || options.final_sample_size == options.first_sample_size
    {
        return Some(first_result);
    }

    let final_values = decor_tail_replicates(
        stats_abs,
        &work.penalty,
        n_total,
        work.es,
        score_type,
        options.final_sample_size,
        base_seed,
        work_idx,
        3_000_003,
        options.final_seeds,
        denom_prob,
        eps_tail,
    );
    summarize_adaptive_tail_values(final_values, options.final_sample_size, eps)
        .map(|(result, _range)| result)
        .or(Some(first_result))
}
