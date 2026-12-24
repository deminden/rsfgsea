use crate::core::ScoreType;
use crate::esruler_compat::EsRulerCompat;

/// Conditional tail probability of one observed score.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MultilevelTail {
    pub p_value: f64,
    pub is_cp_ge_half: bool,
}

/// Estimate multilevel tails for pathways that share the size `k`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_multilevel_group(
    n_total: usize,
    scaled_scores: &[i64],
    k: usize,
    obs_es_list: &[f64],
    score_type: ScoreType,
    sample_size: usize,
    seed: u64,
    eps: f64,
) -> Vec<MultilevelTail> {
    if k == 0 || n_total == 0 || obs_es_list.is_empty() {
        let certain = MultilevelTail {
            p_value: 1.0,
            is_cp_ge_half: true,
        };
        return vec![certain; obs_es_list.len()];
    }

    let pos_ranks: Vec<i64> = scaled_scores.iter().map(|v| v.abs()).collect();
    let mut neg_ranks = pos_ranks.clone();
    neg_ranks.reverse();

    let mut es_pos = EsRulerCompat::new(pos_ranks, sample_size, k, 1.0, false);
    let mut es_neg = EsRulerCompat::new(neg_ranks, sample_size, k, 1.0, false);

    let max_es = obs_es_list
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let min_es = obs_es_list.iter().copied().fold(f64::INFINITY, f64::min);
    if max_es >= 0.0 {
        es_pos.extend(max_es.abs(), seed, eps);
    }
    if min_es < 0.0 {
        es_neg.extend(min_es.abs(), seed, eps);
    }

    let one_sided = score_type != ScoreType::Std;
    obs_es_list
        .iter()
        .map(|es| {
            let ruler = if *es >= 0.0 { &es_pos } else { &es_neg };
            let (p_value, is_cp_ge_half, _) = ruler.get_pvalue(es.abs(), eps, one_sided);
            MultilevelTail {
                p_value,
                is_cp_ge_half,
            }
        })
        .collect()
}
