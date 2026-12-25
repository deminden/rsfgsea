# Changelog

## 0.5.1

### Fixed

- Multilevel runs no longer crash when random gene sets can have only zero scores. This happened with
  small pathways and many zero scores, or with scores so large that others round to zero when they are
  scaled to integers. A zero-sum set compared as equal to every other set, so the order was not
  consistent, and the sort panicked with "user-provided comparison function does not correctly implement a
  total order".
- P-values are now correct for these inputs. **Earlier releases that did not crash returned p-values that
  were too large, often 1.** Rerun multilevel analyses of small pathways on lists with many zero scores.
  A zero-sum set now counts its genes equally, as the simple stage already did.
  Results for all other inputs are byte-identical to 0.5.0.
- These p-values now differ from R `fgsea` 1.38.0, which has the same flaw in its multilevel stage but does
  not crash. See [genes with zero scores](./docs/algorithms.md#genes-with-zero-scores) for a comparison
  with exact p-values.
- GPU screening scores gene sets with only zero scores like the CPU does. Before, it gave them an ES of 0.
- Python and the Rust library reject NaN and infinite scores with a clear message, as the CLI and R already
  did. In Rust, `run_fgsea` panics, and `run_fgsea_gpu` and `run_decor` return an error.

### Documentation

- Multilevel is the default in the CLI, Python, R, GPU, decor and `FgseaOptions`. It already was in 0.5.0, so
  no default changes, and tests now check it. The deprecated functions behave as before: `fgsea` with
  `Some(nperm)` runs simple mode.
- The guides explain that [simple mode](./docs/algorithms.md#simple-mode) cannot return a p-value below about
  `1 / (n_perm + 1)`, when to use it, and that switching modes changes published p-values.
- The decor examples use multilevel instead of simple mode.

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
