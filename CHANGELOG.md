# Changelog

## 0.5.0

### Changed

- Much faster on CPU with byte-identical output. See the
  [timings](./docs/reproducibility.md#speed-since-040).
- Library calls take an options struct:

  | 0.4.0 | 0.5.0 |
  | --- | --- |
  | `fgsea`, `fgsea_with_sample_size`, `fgsea_with_sample_size_and_kind` | `run_fgsea` |
  | `fgsea_multilevel_with_sample_size`, `..._and_kind` | `run_fgsea` |
  | `fgsea_simple_with_sample_size`, `..._and_kind` | `run_fgsea` with `multilevel: false` |
  | `run_gsea_gpu`, `run_gsea_gpu_with_config` | `run_fgsea_gpu` |
  | `fgsea_decor_simple_*` | `run_decor` with `multilevel: false` |
  | `fgsea_decor_multilevel_*` | `run_decor` |

  The old functions still work and are marked deprecated.
- The CLI, Python, and R check options with the same code. Some error messages are worded
  differently.
- Development and CI use Rust 1.101.0. The minimum supported version stays 1.97.1. The R package on
  Windows needs Rust 1.100 or older for as long as Rtools has Binutils below 2.44; the install stops
  with instructions otherwise.
- Dependencies are updated to their latest stable releases, including wgpu 31, pyo3 0.30, and
  special 0.14.
- `vendor.tar.xz`, the offline Cargo bundle of the R package, is built in CI instead of being
  committed. Release tarballs still include it. Installing the R package from a checkout downloads
  the Rust dependencies.

### Removed

- `ExecutionPlan`, `resolve_execution_plan`, and `parse_interface_mode`. Use `GseaRequest`.
- `DecorPreset::SUPPORTED` and `DecorWeightFormula::SUPPORTED`. Use `Keyword::names()`.

### Fixed

- In Python, genes with tied scores keep the order of the `ranks` dict. Before, their order was random
  in each process, so seeded runs could differ.
- The macOS x86_64 download on GitHub is built for Intel. The release workflow built it on an Apple
  silicon runner without setting the target.

## 0.4.0

- Decor GSEA, and Blitz mode with high-precision parity to `blitzgsea` 1.3.54.
