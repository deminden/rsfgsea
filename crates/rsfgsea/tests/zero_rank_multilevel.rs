//! Multilevel runs where some gene sets have only zero ranks.
//!
//! The scores are zero in the input or become zero when ranks are scaled to
//! integers. In 0.5.0 most of these runs panicked in the sort of the samples,
//! and the others returned p-values near 1 for the top-ranked pathway.

use rayon::prelude::*;
use rsfgsea::prelude::*;

const N_GENES: usize = 100;

fn ranked(score: impl Fn(usize) -> f64) -> RankedList {
    let genes = (0..N_GENES).map(|i| format!("G{i:04}")).collect();
    RankedList::new(genes, (0..N_GENES).map(score).collect())
}

fn top_pathway() -> Pathway {
    Pathway {
        name: "top".to_string(),
        description: None,
        genes: (0..3).map(|i| format!("G{i:04}")).collect(),
    }
}

/// Share of all gene sets of size 3 that score at least `observed`, among
/// those with a score of zero or more.
fn exact_p_value(ranks: &RankedList, observed: f64) -> f64 {
    let (_, scaled, _) = ranks.prepare(1.0);
    let stats: Vec<f64> = scaled.iter().map(|&v| v as f64).collect();
    let (mut extreme, mut positive) = (0u32, 0u32);
    for a in 0..N_GENES {
        for b in a + 1..N_GENES {
            for c in b + 1..N_GENES {
                let (es, _) = calculate_es_fgsea(&stats, &[a, b, c], N_GENES, ScoreType::Std);
                extreme += u32::from(es >= observed - 1e-9);
                positive += u32::from(es >= 0.0);
            }
        }
    }
    f64::from(extreme) / f64::from(positive)
}

fn check(ranks: &RankedList) {
    let pathways = [top_pathway()];
    let (es, _) = {
        let (_, scaled, _) = ranks.prepare(1.0);
        let stats: Vec<f64> = scaled.iter().map(|&v| v as f64).collect();
        calculate_es_fgsea(&stats, &[0, 1, 2], N_GENES, ScoreType::Std)
    };
    let exact = exact_p_value(ranks, es);
    for eps in [1e-50, 0.0] {
        let mut p_values: Vec<f64> = (1..=200u64)
            .into_par_iter()
            .map(|seed| {
                let options = FgseaOptions {
                    n_perm: 100,
                    min_size: 2,
                    eps,
                    seed: Some(seed),
                    ..FgseaOptions::default()
                };
                run_fgsea(ranks, &pathways, &options)[0].p_value
            })
            .collect();
        p_values.sort_by(f64::total_cmp);
        let median = (p_values[99] + p_values[100]) / 2.0;
        assert!(
            (median / exact).ln().abs() < 0.2,
            "eps {eps}: median {median}, exact {exact}"
        );
        // Single runs scatter with the 100 permutations and 101 samples.
        assert!(p_values[199] < 6.0 * exact, "largest {}", p_values[199]);
    }
}

#[test]
fn distinct_scores() {
    check(&ranked(|i| 5.0 - 0.1003 * i as f64));
}

#[test]
fn tied_scores_without_zeros() {
    check(&ranked(|i| {
        if i < 47 {
            7000.0
        } else {
            1.0 - 0.013 * i as f64
        }
    }));
}

#[test]
fn tied_scores_and_zeros() {
    check(&ranked(|i| if i < 47 { 7000.0 } else { 0.0 }));
}

#[test]
fn twenty_scores_and_zeros() {
    check(&ranked(|i| 20.0 - i.min(20) as f64));
}

#[test]
fn ranks_that_scale_to_zero() {
    let ranks = ranked(|i| {
        if i < 5 {
            1e12 - i as f64 * 1e10
        } else {
            1.0 - 0.01 * i as f64
        }
    });
    assert!(ranks.scores.iter().all(|&score| score != 0.0));
    let (_, scaled, _) = ranks.prepare(1.0);
    assert_eq!(scaled.iter().filter(|&&rank| rank == 0).count(), 95);
    check(&ranks);
}

#[test]
fn all_zero_scores() {
    check(&ranked(|_| 0.0));
}

#[test]
fn negative_scores_mirror_positive_ones() {
    let ranks = ranked(|i| -((i as f64 - 79.0).max(0.0)));
    let genes = (97..100).map(|i| format!("G{i:04}")).collect();
    let pathway = Pathway {
        genes,
        ..top_pathway()
    };
    let mirrored = ranked(|i| (20.0 - i as f64).max(0.0));
    for (score_type, mirror_type) in [
        (ScoreType::Std, ScoreType::Std),
        (ScoreType::Neg, ScoreType::Pos),
    ] {
        let median = |ranks: &RankedList, pathway: &Pathway, score_type| {
            let mut p_values: Vec<f64> = (1..=200u64)
                .into_par_iter()
                .map(|seed| {
                    let options = FgseaOptions {
                        min_size: 2,
                        seed: Some(seed),
                        score_type,
                        ..FgseaOptions::default()
                    };
                    run_fgsea(ranks, std::slice::from_ref(pathway), &options)[0].p_value
                })
                .collect();
            p_values.sort_by(f64::total_cmp);
            p_values[100]
        };
        let down = median(&ranks, &pathway, score_type);
        let up = median(&mirrored, &top_pathway(), mirror_type);
        assert!((down / up).ln().abs() < 0.2, "{down} {up}");
    }
}
