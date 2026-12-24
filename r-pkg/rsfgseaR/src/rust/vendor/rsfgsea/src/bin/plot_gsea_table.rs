#[path = "common/mod.rs"]
mod common;

use anyhow::{Result, bail};
use clap::Parser;
use common::keyword;
use rsfgsea::prelude::*;
use rsfgsea::resolve_rng_seed;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Write a multi-pathway GSEA table plot as PNG"
)]
struct Args {
    #[arg(short, long)]
    ranks: PathBuf,

    #[arg(short, long)]
    gmt: PathBuf,

    #[arg(short, long, num_args = 1..)]
    pathway: Vec<String>,

    #[arg(short, long)]
    output: PathBuf,

    #[arg(short = 'n', long = "nPermSimple", default_value_t = 1000)]
    n_perm_simple: usize,

    #[arg(long = "nperm")]
    nperm: Option<usize>,

    #[arg(short, long)]
    seed: Option<u64>,

    #[arg(long = "minSize", visible_alias = "min-size", default_value_t = 1)]
    min_size: usize,

    #[arg(long = "maxSize")]
    max_size: Option<usize>,

    #[arg(long, default_value_t = 1e-50)]
    eps: f64,

    #[arg(
        long = "sampleSize",
        visible_alias = "sample-size",
        default_value_t = 101
    )]
    sample_size: usize,

    #[arg(long = "scoreType", visible_alias = "score-type", value_parser = keyword::<ScoreType>(), default_value_t = ScoreType::Std)]
    score_type: ScoreType,

    #[arg(
        long = "gseaParam",
        visible_alias = "gsea-param",
        default_value_t = 1.0
    )]
    gsea_param: f64,

    #[arg(long, value_parser = keyword::<InterfaceMode>(), default_value_t = InterfaceMode::Fgsea)]
    mode: InterfaceMode,

    #[arg(long, default_value_t = 0)]
    nproc: usize,

    #[arg(long = "width-in", visible_alias = "width", default_value_t = 5.6)]
    width_inches: f64,

    #[arg(long = "height-in", visible_alias = "height")]
    height_inches: Option<f64>,

    #[arg(long, default_value_t = 300)]
    dpi: u32,

    #[arg(long, default_value_t = false)]
    transparent_background: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let seed = resolve_rng_seed(args.seed);
    if args.mode == InterfaceMode::Blitz {
        bail!("--mode blitz is not supported here; use fgsea, multilevel or simple.");
    }
    let request = GseaRequest {
        mode: args.mode,
        nproc: args.nproc,
        n_perm_simple: args.n_perm_simple,
        nperm: args.nperm,
        seed: Some(seed),
        min_size: Some(args.min_size),
        max_size: args.max_size,
        eps: args.eps,
        score_type: args.score_type,
        gsea_param: args.gsea_param,
        sample_size: args.sample_size,
        ..GseaRequest::default()
    };
    request.validate(Frontend::Cli)?;
    if args.gsea_param < 0.0 || !args.gsea_param.is_finite() {
        bail!("--gseaParam must be finite and >= 0.");
    }
    if args.nproc > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.nproc)
            .build_global()?;
    }

    let ranks = read_ranked_list(&args.ranks)?;
    let pathway_db = read_gmt(&args.gmt)?;
    let pathway_map: HashMap<String, Pathway> = pathway_db
        .pathways
        .iter()
        .cloned()
        .map(|pathway| (pathway.name.clone(), pathway))
        .collect();
    let selected_pathways: Vec<Pathway> = args
        .pathway
        .iter()
        .map(|name| {
            pathway_map.get(name).cloned().ok_or_else(|| {
                anyhow::anyhow!("Pathway '{}' was not found in {}", name, args.gmt.display())
            })
        })
        .collect::<Result<_>>()?;

    let results = request.run(&ranks, &pathway_db.pathways, None)?;

    write_gsea_table_plot_png(
        &ranks,
        &selected_pathways,
        &results,
        &args.output,
        args.gsea_param,
        &GseaTablePlotOptions {
            width_inches: args.width_inches,
            height_inches: args.height_inches,
            dpi: args.dpi,
            transparent_background: args.transparent_background,
        },
    )?;

    Ok(())
}
