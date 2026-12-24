# rsfgsea

High-performance Rust implementation of preranked Gene Set Enrichment Analysis (GSEA), with decor, classic fgsea-compatible, and native blitz workflows.

What it focuses on:

- redundancy-aware decor enrichment for expression-correlated pathway genes
- classic fgsea-compatible simple and multilevel workflows
- native blitzGSEA-compatible execution
- library and CLI use from one Rust crate
- deterministic parity-focused CPU path
- optional hybrid GPU acceleration for large simple-stage screening

Benchmark results, with their workloads and hardware, are in the
[Reproducibility Guide](https://github.com/deminden/rsfgsea/blob/main/docs/reproducibility.md).

Run the local optimization benchmark with:

```bash
cargo bench -p rsfgsea --bench gsea_bench
```

On the current 63,904-rank, 5,324-result CPU multilevel audit against R fgsea:

- ES and NES are exact for every pathway
- max `|pval|` diff: `8.3e-17`
- max `|padj|` diff: `2.8e-16`

## Install

Library:

```toml
[dependencies]
rsfgsea = "0.4.0"
```

CLI:

```bash
cargo install rsfgsea
```

Building needs Rust 1.97.1 or newer.

## Minimal Rust Example

The `FgseaOptions` interface below is new in 0.5.0, which is not released yet. Release
0.4.0 on crates.io has the older functions with positional arguments. See the
[changelog](https://github.com/deminden/rsfgsea/blob/main/CHANGELOG.md) for how they map.

```rust
use rsfgsea::prelude::*;

let ranks = RankedList::new(
    vec!["g1".into(), "g2".into(), "g3".into(), "g4".into()],
    vec![2.0, 1.0, -1.0, -2.0],
);

let pathways = vec![
    Pathway {
        name: "PW_A".into(),
        description: None,
        genes: vec!["g1".into(), "g2".into()],
    },
];

let options = FgseaOptions {
    seed: Some(42),
    ..FgseaOptions::default()
};
let results = run_fgsea(&ranks, &pathways, &options);

println!("{}", results[0].pathway_name);
```

## CLI

```bash
rsfgsea \
  --ranks data/example.rnk \
  --gmt data/pathways.gmt \
  --output results.tsv
```

For deeper usage, benchmarks, parity notes, and reproducibility details, see the main repository:
<https://github.com/deminden/rsfgsea>
