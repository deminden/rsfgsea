#[path = "../common/mod.rs"]
mod common;

mod args;

use anyhow::Result;
use args::Args;
use clap::Parser;
use rsfgsea::prelude::*;
use rsfgsea::resolve_rng_seed;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let args = Args::parse();
    let seed = if args.mode == InterfaceMode::Blitz {
        args.seed.unwrap_or(0)
    } else {
        resolve_rng_seed(args.seed)
    };
    let (request, tuning) = args.to_request(seed)?;
    if args.nproc > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.nproc)
            .build_global()?;
    }

    println!("Loading ranks from {}...", args.ranks.display());
    let ranks = read_ranked_list(&args.ranks)?;
    println!("Loaded {} genes.", ranks.len());

    println!("Loading pathways from {}...", args.gmt.display());
    let pathways = read_gmt(&args.gmt)?.pathways;
    println!("Loaded {} pathways.", pathways.len());

    println!(
        "Running method={} mode={} (nPermSimple={}, nperm={:?})...",
        args.method, args.mode, args.n_perm_simple, args.nperm
    );
    println!("Using RNG seed: {seed}");

    let start = Instant::now();
    let decor_cache = if request.method == EnrichmentMethod::Decor {
        load_decor_cache(&request, &tuning, &pathways, &args.gmt)?
    } else {
        None
    };
    if request.gpu {
        report_gpu_plan(&request);
    }
    let results = request.run(&ranks, &pathways, decor_cache.as_ref())?;
    let duration = start.elapsed();
    println!("GSEA computation took: {:.2?}", duration);
    println!("GSEA_COMP_TIME_MS: {}", duration.as_millis());

    println!("Writing results to {}...", args.output.display());
    write_results(&args.output, &results)?;

    println!("Done.");
    Ok(())
}

fn load_decor_cache(
    request: &GseaRequest,
    tuning: &DecorTuning,
    pathways: &[Pathway],
    gmt: &Path,
) -> Result<Option<DecorCache>> {
    let options = &request.decor;
    let cache_path = options.cache_path.as_deref().unwrap_or(Path::new(""));
    if cache_path.exists() {
        println!("Checking decor cache: {}", cache_path.display());
    } else {
        println!("Decor cache not found: {}", cache_path.display());
    }
    if let Some(expression_path) = &options.expression_path {
        println!("Decor expression: {}", expression_path.display());
    }
    let Some((cache, status)) = request.load_decor_cache(pathways, gmt)? else {
        return Ok(None);
    };
    match status {
        DecorCacheStatus::Reused => {
            println!("Reusing compatible decor cache: {}", cache_path.display());
        }
        DecorCacheStatus::Built | DecorCacheStatus::Rebuilt => println!(
            "Decor cache {}: {} pathways, {} pathway-gene scores",
            if status == DecorCacheStatus::Built {
                "built"
            } else {
                "rebuilt"
            },
            cache.metadata.n_pathways,
            cache.metadata.n_rows
        ),
    }

    let preset = tuning.preset;
    if let Some(stringency) = tuning.stringency {
        println!(
            "Decor stringency={} resolved to preset={} ({})",
            stringency.stringency, preset.preset, stringency.band
        );
    }
    println!("Decor preset={}", preset.preset);
    println!(
        "Decor resolved preset: weight_formula={}, alpha={}, threshold_tau={}",
        preset.weight_formula, preset.alpha, preset.threshold_tau
    );
    println!(
        "Decor effective preset: weight_formula={}, alpha={}, threshold_tau={}",
        options.weight_formula, options.alpha, options.threshold_tau
    );
    if let Some(target) = preset.target_median_penalty {
        println!("Decor target median penalty={target}");
    }
    if let Some(tail) = request.decor_tail.filter(|_| request.uses_multilevel()) {
        println!(
            "Decor tail reliability=adaptive: p<={}, log2err>={}, first sampleSize={} seeds={}, final sampleSize={} seeds={}, max -log10(p) range={}",
            tail.pvalue_threshold,
            tail.log2err_threshold,
            tail.first_sample_size,
            tail.first_seeds,
            tail.final_sample_size,
            tail.final_seeds,
            tail.max_log10_range
        );
    }
    Ok(Some(cache))
}

fn report_gpu_plan(request: &GseaRequest) {
    println!(
        "GPU hybrid path enabled: simple-stage screening on GPU, multilevel refinement on CPU."
    );
    if let Some(nperm) = request.nperm {
        println!("GPU wrapper forced into simple-only mode via --nperm={nperm}.");
    }
}

fn write_results(path: &Path, results: &[EnrichmentResult]) -> Result<()> {
    let mut out = File::create(path)?;
    writeln!(
        out,
        "pathway\tsize\tes\tnes\tpval\tpadj\tlog2err\tleading_edge"
    )?;
    for res in results {
        let export = res.export();
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            export.pathway,
            export.size,
            export.es,
            format_optional_float(export.nes),
            export.pval,
            format_optional_float(export.padj),
            format_optional_float(export.log2err),
            res.leading_edge_csv()
        )?;
    }
    Ok(())
}

fn format_optional_float(value: Option<f64>) -> String {
    value
        .map(|value| value.to_string())
        .unwrap_or_else(|| "NA".to_string())
}

#[cfg(test)]
mod output_tests {
    use super::format_optional_float;

    #[test]
    fn optional_float_format_is_round_trip_and_preserves_missingness() {
        let values = [0.1, -0.0, f64::MIN_POSITIVE, f64::from_bits(1), f64::MAX];
        for value in values {
            let rendered = format_optional_float(Some(value));
            let parsed = rendered.parse::<f64>().unwrap();
            assert_eq!(parsed.to_bits(), value.to_bits(), "rendered={rendered}");
        }
        assert_eq!(format_optional_float(None), "NA");
    }
}
