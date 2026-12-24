//! Prepare the ranked signature and match pathways to it.

use super::compat::{PythonIntSet, PythonStringSet, numpy_pairwise_sum_f64};
use crate::core::{Pathway, RankedList};
use std::collections::{HashMap, HashSet};

#[derive(Clone)]
pub(super) struct BlitzSignature {
    pub(super) genes: Vec<String>,
    pub(super) abs_scores: Vec<f64>,
    pub(super) gene_to_idx: HashMap<String, usize>,
}

#[derive(Clone)]
pub(super) struct CleanedPathway {
    pub(super) name: String,
    pub(super) genes: Vec<String>,
    pub(super) hit_indices: Vec<usize>,
    pub(super) sorted_hit_indices: Vec<usize>,
    pub(super) leading_hits: PythonIntSet,
}

pub(super) fn prepare_signature(ranks: &RankedList, center: bool) -> BlitzSignature {
    let mut rows = ranks
        .genes
        .iter()
        .cloned()
        .zip(ranks.scores.iter().copied())
        .enumerate()
        .map(|(idx, (gene, score))| (idx, gene, score))
        .collect::<Vec<_>>();
    rows.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut genes = Vec::new();
    let mut scores = Vec::new();
    let mut seen = HashSet::new();
    for (_, gene, score) in rows {
        if seen.insert(gene.clone()) {
            genes.push(gene);
            scores.push(score);
        }
    }
    if center && !scores.is_empty() {
        let mean = numpy_pairwise_sum_f64(&scores) / scores.len() as f64;
        for score in &mut scores {
            *score -= mean;
        }
    }
    let abs_scores = scores.iter().map(|v| v.abs()).collect::<Vec<_>>();
    let gene_to_idx = genes
        .iter()
        .enumerate()
        .map(|(i, gene)| (gene.clone(), i))
        .collect();
    BlitzSignature {
        genes,
        abs_scores,
        gene_to_idx,
    }
}

pub(super) fn clean_pathways(
    pathways: &[Pathway],
    signature: &BlitzSignature,
) -> Vec<CleanedPathway> {
    let signature_genes = signature.genes.iter().cloned().collect::<HashSet<_>>();
    let signature_set_order = PythonStringSet::from_iter(signature.genes.iter().cloned());
    pathways
        .iter()
        .map(|pathway| {
            // Match CPython set intersection order so leading-edge output stays
            // bit-for-bit comparable with the blitz reference implementation.
            let gene_set = PythonStringSet::from_iter(pathway.genes.iter().cloned());
            let genes = if gene_set.len() <= signature_genes.len() {
                gene_set.intersection_new_set_order(&signature_genes)
            } else {
                signature_set_order.intersection_new_set_order(&gene_set.members())
            };
            let hit_indices = genes
                .iter()
                .filter_map(|gene| signature.gene_to_idx.get(gene).copied())
                .collect::<Vec<_>>();
            let mut sorted_hit_indices = hit_indices.clone();
            sorted_hit_indices.sort_unstable();
            let leading_gene_set = PythonStringSet::from_iter(genes.iter().cloned());
            let leading_hits = PythonIntSet::from_iter(
                leading_gene_set
                    .iter_values()
                    .filter_map(|gene| signature.gene_to_idx.get(gene).copied()),
            );
            CleanedPathway {
                name: pathway.name.clone(),
                genes,
                hit_indices,
                sorted_hit_indices,
                leading_hits,
            }
        })
        .collect()
}

pub(super) fn max_cleaned_library_size(library: &[CleanedPathway]) -> usize {
    library
        .iter()
        .map(|pathway| pathway.genes.len())
        .max()
        .unwrap_or(1)
        .max(1)
}
