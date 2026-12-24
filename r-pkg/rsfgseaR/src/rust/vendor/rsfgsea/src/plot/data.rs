//! Numbers behind the plots.

use super::{EnrichmentPlotData, GseaTablePlotData, GseaTablePlotRow};
use crate::algo_support::{build_gene_index, extract_pathway_hits};
use crate::core::{EnrichmentResult, Pathway, RankedList, ScoreType};
use anyhow::{Result, bail};
use std::collections::HashMap;

pub fn build_enrichment_plot_data(
    ranks: &RankedList,
    pathway: &Pathway,
    score_type: ScoreType,
    gsea_param: f64,
) -> Result<EnrichmentPlotData> {
    if ranks.is_empty() {
        bail!("ranks must not be empty");
    }
    if gsea_param < 0.0 || !gsea_param.is_finite() {
        bail!("gsea_param must be a finite value greater than or equal to 0");
    }

    let gene_to_idx = build_gene_index(ranks);
    let hits = extract_pathway_hits(pathway, &gene_to_idx);
    if hits.is_empty() {
        bail!(
            "pathway '{}' has no genes present in the ranked list",
            pathway.name
        );
    }
    if hits.len() == ranks.len() {
        bail!(
            "pathway '{}' covers the full ranked list and cannot produce an enrichment curve",
            pathway.name
        );
    }

    let n_total = ranks.len();
    let n_hits = hits.len();
    let miss_penalty = 1.0 / (n_total - n_hits) as f64;
    let mut hit_cursor = 0usize;
    let mut hit_weights = Vec::with_capacity(n_hits);
    let mut norm = 0.0;
    for &idx in &hits {
        let weight = ranks.scores[idx].abs().powf(gsea_param);
        hit_weights.push(weight);
        norm += weight;
    }
    if norm == 0.0 {
        norm = n_hits as f64;
        hit_weights.fill(1.0);
    }

    let mut running = 0.0;
    let mut es_pos = f64::NEG_INFINITY;
    let mut es_neg = f64::INFINITY;
    let mut points = Vec::with_capacity(n_total + 1);
    points.push((0usize, 0.0));

    for i in 0..n_total {
        if hit_cursor < n_hits && hits[hit_cursor] == i {
            running += hit_weights[hit_cursor] / norm;
            hit_cursor += 1;
        } else {
            running -= miss_penalty;
        }
        es_pos = es_pos.max(running);
        es_neg = es_neg.min(running);
        points.push((i + 1, running));
    }

    let es = match score_type {
        ScoreType::Pos => es_pos,
        ScoreType::Neg => es_neg,
        ScoreType::Std => {
            if es_pos > -es_neg {
                es_pos
            } else if es_pos < -es_neg {
                es_neg
            } else {
                0.0
            }
        }
    };

    Ok(EnrichmentPlotData {
        pathway_name: pathway.name.clone(),
        hit_positions: hits.into_iter().map(|idx| idx + 1).collect(),
        running_score: points,
        es,
    })
}

pub fn build_gsea_table_plot_data(
    ranks: &RankedList,
    pathways: &[Pathway],
    results: &[EnrichmentResult],
    gsea_param: f64,
) -> Result<GseaTablePlotData> {
    if ranks.is_empty() {
        bail!("ranks must not be empty");
    }
    if pathways.is_empty() {
        bail!("pathways must not be empty");
    }
    if gsea_param < 0.0 || !gsea_param.is_finite() {
        bail!("gsea_param must be a finite value greater than or equal to 0");
    }

    let gene_to_idx = build_gene_index(ranks);
    let normalized_stats = build_normalized_rank_stats(ranks, gsea_param)?;
    let stats_min = normalized_stats
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .min(0.0);
    let stats_max = normalized_stats
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(0.0);

    let result_by_name: HashMap<&str, &EnrichmentResult> = results
        .iter()
        .map(|row| (row.pathway_name.as_str(), row))
        .collect();

    let mut rows = Vec::with_capacity(pathways.len());
    for pathway in pathways {
        let hit_indices = extract_pathway_hits(pathway, &gene_to_idx);
        if hit_indices.is_empty() {
            continue;
        }

        let result = result_by_name
            .get(pathway.name.as_str())
            .copied()
            .ok_or_else(|| {
                anyhow::anyhow!("pathway '{}' missing from fgsea results", pathway.name)
            })?;
        let nes = result.nes.ok_or_else(|| {
            anyhow::anyhow!("pathway '{}' is missing NES in fgsea results", pathway.name)
        })?;
        let padj = result.padj.ok_or_else(|| {
            anyhow::anyhow!(
                "pathway '{}' is missing padj in fgsea results",
                pathway.name
            )
        })?;

        rows.push(GseaTablePlotRow {
            pathway_name: pathway.name.clone(),
            display_name: format_pathway_display_name(&pathway.name),
            hit_positions: hit_indices.iter().map(|idx| idx + 1).collect(),
            hit_values: hit_indices
                .iter()
                .map(|&idx| normalized_stats[idx])
                .collect(),
            nes,
            pval: result.p_value,
            padj,
        });
    }

    if rows.is_empty() {
        bail!("none of the requested pathways have genes present in the ranked list");
    }

    let rank_count = ranks.len();
    let x_ticks = vec![
        0usize,
        rank_count / 4,
        rank_count / 2,
        (rank_count * 3) / 4,
        rank_count,
    ];

    Ok(GseaTablePlotData {
        row_count: rows.len(),
        rank_count,
        x_ticks,
        stats_min,
        stats_max,
        rows,
    })
}

pub(super) fn build_normalized_rank_stats(ranks: &RankedList, gsea_param: f64) -> Result<Vec<f64>> {
    let mut stats_adj: Vec<f64> = ranks
        .scores
        .iter()
        .map(|&score| score.signum() * score.abs().powf(gsea_param))
        .collect();
    let max_abs = stats_adj
        .iter()
        .map(|value| value.abs())
        .fold(0.0f64, f64::max);
    if !max_abs.is_finite() {
        bail!("failed to compute finite adjusted stats");
    }
    if max_abs > 0.0 {
        for value in &mut stats_adj {
            *value /= max_abs;
        }
    }
    Ok(stats_adj)
}

pub(super) fn format_pathway_display_name(name: &str) -> String {
    let trimmed = name.split('%').next().unwrap_or(name);
    trimmed.replace('_', " ")
}
