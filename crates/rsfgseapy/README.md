# rsfgseapy

Python bindings for `rsfgsea`, a Rust implementation of preranked gene set enrichment analysis with decor, classic fgsea-compatible, and native blitz workflows.

## What It Exposes

The package exposes three public entrypoints:

- `run_gsea_py(...)`
- `write_enrichment_plot_png_py(...)`
- `write_gsea_table_plot_png_py(...)`

The API intentionally keeps fgsea-style parameter names while exposing decor first, classic fgsea-compatible modes second, and native blitz third:

- `method="decor"` / `method="classic"`
- `decor_cache`, `decor_expression`, `decor_preset`, `decor_stringency`
- `mode="fgsea"`
- `mode="simple"`
- `mode="multilevel"`
- `mode="blitz"`
- `nPermSimple`
- `seed`
- `nperm`
- `minSize`
- `maxSize`
- `sampleSize`
- `scoreType`
- `gseaParam`
- `blitz_anchors`, `blitz_symmetric`, `blitz_center`, `blitz_accuracy`, `blitz_deep_accuracy`, `blitz_signature_cache`

## Installation

From PyPI:

```bash
pip install rsfgseapy
```

From a repository:

```bash
git clone https://github.com/deminden/rsfgsea
cd rsfgsea
cd crates/rsfgseapy
maturin develop --release
```

Building from source needs Rust 1.97.1 or newer.

## Input Shape

`ranks`

- Python mapping of `gene -> score`
- values must be finite numeric scores

`gmt_path`

- path to a GMT file

## Performance and Precision

The Python package calls the same Rust backend as the CLI and R wrapper.
Current benchmark protocols, results, and Blitz precision evidence are owned by:

- https://github.com/deminden/rsfgsea/blob/main/docs/reproducibility.md

## Decor Example

Decor is CPU-only. It uses fixed-permutation simple runs when `nperm` is set,
and decor multilevel refinement when `mode="multilevel"` or wrapper mode omits
`nperm`.

```python
import rsfgseapy

results = rsfgseapy.run_gsea_py(
    ranks={"TP53": 3.1, "MYC": 2.8, "ACTB": -1.2},
    gmt_path="pathways.gmt",
    method="decor",
    decor_cache="cache/pathways.decor.tsv",
    decor_expression="data/expression.tsv",
)
```

## Classic Minimal Example

Wrapper mode with defaults is the closest match to the standard R `fgsea` interface.

```python
import rsfgseapy

results = rsfgseapy.run_gsea_py(
    ranks={"GENE_A": 2.0, "GENE_B": 1.0, "GENE_C": -1.0, "GENE_D": -2.0},
    gmt_path="pathways.gmt",
)

for row in results:
    print(row["pathway"], row["pval"])
```

## Classic Full Example

```python
import rsfgseapy

ranks = {
    "GENE_A": 3.2,
    "GENE_B": 1.7,
    "GENE_C": -2.4,
    "GENE_D": -3.1,
}

results = rsfgseapy.run_gsea_py(
    ranks=ranks,
    gmt_path="pathways.gmt",
    mode="fgsea",
    gpu=False,
    nPermSimple=100000,
    seed=None,
    nperm=None,
    minSize=1,
    maxSize=None,
    eps=1e-50,
    sampleSize=101,
    scoreType="std",
    gseaParam=1.0,
    nproc=0,
)

for row in results:
    print(row["pathway"], row["nes"], row["pval"])
```

## Blitz Example

Blitz mode is a native Rust implementation of the `blitzgsea.gsea()` workflow.

```python
import rsfgseapy

results = rsfgseapy.run_gsea_py(
    ranks={"TP53": 3.1, "MYC": 2.8, "ACTB": -1.2, "GATA3": -2.0, "ESR1": 1.5},
    gmt_path="pathways.gmt",
    mode="blitz",
)
```

`blitz_signature_cache=True` reuses native blitz null-model fits for repeated identical calls in the same Python process. Set it to `False` to force cold calibration.

## Plotting

```python
import rsfgseapy

rsfgseapy.write_enrichment_plot_png_py(
    ranks={"GENE_A": 2.0, "GENE_B": 1.0, "GENE_C": -1.0, "GENE_D": -2.0},
    pathway_genes=["GENE_A", "GENE_B"],
    output_path="enrichment.png",
    pathway_name="PW_A",
    dpi=300,
    title="PW_A",
)
```

For multi-pathway summaries:

```python
import rsfgseapy

rsfgseapy.write_gsea_table_plot_png_py(
    ranks={"GENE_A": 2.0, "GENE_B": 1.0, "GENE_C": -1.0, "GENE_D": -2.0},
    pathways=[("PW_A", ["GENE_A", "GENE_B"]), ("PW_B", ["GENE_C", "GENE_D"])],
    results=[
        {"pathway": "PW_A", "nes": 1.5, "pval": 0.01, "padj": 0.02},
        {"pathway": "PW_B", "nes": -1.4, "pval": 0.03, "padj": 0.05},
    ],
    output_path="table.png",
    dpi=300,
)
```

All plotting parameters are available in the Python API; the examples above keep
only the most common publication-oriented overrides visible.

For the full cross-interface plotting guide, see:

- https://github.com/deminden/rsfgsea/blob/main/docs/plotting.md

## `nPermSimple` vs `nperm`

These two names come from fgsea and they are not interchangeable.

`nPermSimple`

- the normal simple-stage permutation count
- used by default in wrapper mode
- tune this when you want a different wrapper screening budget

`nperm`

- explicit fixed-permutation override
- in wrapper mode, setting `nperm` forces simple-mode execution instead of multilevel refinement
- leave this as `None` unless you intentionally want simple mode

Practical rule:

- leave `seed=None` for a fresh random run, or set `seed=<int>` for reproducibility
- light users: keep `nperm=None`
- use `nPermSimple` to tune the default wrapper behavior
- only set `nperm` when you deliberately want fixed-permutation simple execution; the smallest
  p-value is then about `1 / (nperm + 1)` and all p-values change. See
  [when to use it](https://github.com/deminden/rsfgsea/blob/main/docs/algorithms.md#simple-mode)
- for CPU/GPU or R/GPU comparisons, prefer `nPermSimple=100000` as a practical
  baseline; use `10000` only as a smoke tier and `1000000` for final
  tail/stress checks when runtime allows

## Reproducible Results

Set `seed=<int>` to get the same draws in every run, whatever `nproc` is.

Genes with exactly equal scores keep the order in which `ranks` lists them, as in the CLI and the R
package. Releases up to 0.4.0 order them at random in each process, so break
ties before the call there.

## Returned Results

Each result row is a dictionary with:

- `pathway`
- `size`
- `es`
- `nes`
- `pval`
- `padj`
- `log2err`
- `leading_edge`

`leading_edge` is returned as a Python list of genes.

## GPU Support

`gpu=True` enables the hybrid GPU path when the extension is built with the `gpu` feature.

Current behavior:

- GPU accelerates simple-stage screening
- CPU performs parity-focused multilevel refinement

If the extension is built without GPU support, `gpu=True` raises a runtime error.

On WSL2, CUDA can be visible while WebGPU still selects Mesa `llvmpipe`. If
`nvidia-smi` works but `gpu=True` fails with a `llvmpipe` adapter error, start
Python with Mesa's D3D12 path enabled:

```bash
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
```

For older builds or adapter debugging, also try `WGPU_BACKEND=gl` and
`RSFGSEA_GPU_ALLOW_GL=1`.

## Supported Python Versions

The package metadata targets Python 3.10 and newer.

## Project Links

- Repository: https://github.com/deminden/rsfgsea
- Main project docs: https://github.com/deminden/rsfgsea/tree/main/docs
- Rust crate: https://crates.io/crates/rsfgsea
