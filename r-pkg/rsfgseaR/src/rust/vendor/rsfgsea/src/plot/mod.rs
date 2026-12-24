//! Enrichment and GSEA table plots as PNG.

mod axis;
mod data;
mod draw;
mod enrichment;
mod table;

pub use data::{build_enrichment_plot_data, build_gsea_table_plot_data};
pub use enrichment::write_enrichment_plot_png;
pub use table::write_gsea_table_plot_png;

#[derive(Debug, Clone)]
pub struct EnrichmentPlotOptions {
    pub width_inches: f64,
    pub height_inches: f64,
    pub dpi: u32,
    pub transparent_background: bool,
    pub title: Option<String>,
}

impl Default for EnrichmentPlotOptions {
    fn default() -> Self {
        Self {
            width_inches: 3.0,
            height_inches: 2.2,
            dpi: 300,
            transparent_background: false,
            title: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EnrichmentPlotData {
    pub pathway_name: String,
    pub hit_positions: Vec<usize>,
    pub running_score: Vec<(usize, f64)>,
    pub es: f64,
}

#[derive(Debug, Clone)]
pub struct GseaTablePlotOptions {
    pub width_inches: f64,
    pub height_inches: Option<f64>,
    pub dpi: u32,
    pub transparent_background: bool,
}

impl Default for GseaTablePlotOptions {
    fn default() -> Self {
        Self {
            width_inches: 5.6,
            height_inches: None,
            dpi: 300,
            transparent_background: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GseaTablePlotRow {
    pub pathway_name: String,
    pub display_name: String,
    pub hit_positions: Vec<usize>,
    pub hit_values: Vec<f64>,
    pub nes: f64,
    pub pval: f64,
    pub padj: f64,
}

#[derive(Debug, Clone)]
pub struct GseaTablePlotData {
    pub row_count: usize,
    pub rank_count: usize,
    pub x_ticks: Vec<usize>,
    pub stats_min: f64,
    pub stats_max: f64,
    pub rows: Vec<GseaTablePlotRow>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::EnrichmentResult;
    use crate::core::{Pathway, RankedList, ScoreType};

    #[test]
    fn build_plot_data_tracks_hits_and_curve() {
        let ranks = RankedList::new(
            vec!["g1".into(), "g2".into(), "g3".into(), "g4".into()],
            vec![2.0, 1.0, -1.0, -2.0],
        );
        let pathway = Pathway {
            name: "PW_A".into(),
            description: None,
            genes: vec!["g1".into(), "g2".into()],
        };

        let data = build_enrichment_plot_data(&ranks, &pathway, ScoreType::Std, 1.0).unwrap();
        assert_eq!(data.hit_positions, vec![1, 2]);
        assert_eq!(data.running_score.len(), 5);
        assert!(data.es > 0.0);
    }

    #[test]
    fn build_table_plot_data_keeps_requested_order_and_metrics() {
        let ranks = RankedList::new(
            vec!["g1".into(), "g2".into(), "g3".into(), "g4".into()],
            vec![4.0, 2.0, -1.0, -3.0],
        );
        let pathways = vec![
            Pathway {
                name: "PW_B".into(),
                description: None,
                genes: vec!["g4".into(), "g3".into()],
            },
            Pathway {
                name: "PW_A".into(),
                description: None,
                genes: vec!["g1".into(), "g2".into()],
            },
        ];
        let results = vec![
            EnrichmentResult {
                pathway_name: "PW_A".into(),
                size: 2,
                es: 0.5,
                nes: Some(1.4),
                p_value: 0.001,
                padj: Some(0.01),
                log2err: None,
                leading_edge: vec![],
            },
            EnrichmentResult {
                pathway_name: "PW_B".into(),
                size: 2,
                es: -0.4,
                nes: Some(-1.2),
                p_value: 0.02,
                padj: Some(0.05),
                log2err: None,
                leading_edge: vec![],
            },
        ];

        let plot = build_gsea_table_plot_data(&ranks, &pathways, &results, 1.0).unwrap();
        assert_eq!(plot.rows.len(), 2);
        assert_eq!(plot.rows[0].pathway_name, "PW_B");
        assert_eq!(plot.rows[0].display_name, "PW B");
        assert_eq!(plot.rows[1].pathway_name, "PW_A");
        assert_eq!(plot.rows[0].nes, -1.2);
        assert_eq!(plot.rows[1].padj, 0.01);
    }
}
