# Development Guide

## Workspace Layout

Main crates:

- `crates/rsfgsea`: core algorithms, public Rust API, and CLI binaries
- `crates/rsfgseapy`: Python bindings

Inside `crates/rsfgsea/src`:

- `options.rs`, `bindings.rs`: `FgseaOptions` for library calls, and `GseaRequest`, the option checks
  and mode dispatch shared by the CLI, Python, and R. Add new options here, not in one frontend.
- `keyword.rs`: names and parsing of option values such as score types and presets
- `algo.rs`, `fastgsea_compat.rs`: classic runs and their permutations
- `multilevel.rs`, `esruler_compat.rs`: multilevel p-values
- `rng_compat.rs`: random numbers that match fgsea, R, and NumPy
- `decor/`, `blitz/`, `plot/`: one directory per track
- `gpu/`, `gpu_algo.rs`: the optional hybrid GPU path
- `legacy.rs`: deprecated functions with positional arguments; do not add to it

Supporting directories:

- `scripts/`: local data-prep and parity helpers
- `tests/`: integration-level validation assets
- `results/`: benchmark and parity outputs
- `r-pkg/`: R package sources
- `reference/blitz/`: exact Python/Blitz reference project and lockfile
- `docs/evidence/`: small, reviewable machine-readable audit summaries

R package maintenance:

- `scripts/sync_r_vendor.sh`: refreshes the vendored Rust core used by `r-pkg/rsfgseaR`
- `scripts/build_r_vendor_bundle.sh`: builds `vendor.tar.xz`, the offline Cargo bundle shipped in
  the R source tarball; generated locally and in CI, never committed
- `r-pkg/rsfgseaR/cleanup`: removes generated R package build artifacts before packaging/checks

Toolchain:

- `rust-toolchain.toml` and CI build with Rust 1.101.0
- the R package on Windows is the exception and uses Rust 1.100.0, also in CI: Rust 1.101 and newer
  need Binutils 2.44 there, and Rtools45 has 2.43. `tools/msrv.R` stops an install with that
  combination, because the package would crash R.
- the minimum supported version is 1.97.1, set as `rust-version` in the crates and in the R package's
  `SystemRequirements`; check it with `cargo +1.97.1 check --workspace --all-targets`

## What To Keep Stable

Treat these as user-facing contracts:

- ranked-list parsing rules
- GMT parsing rules
- result column names and meanings
- wrapper/simple/multilevel mode semantics
- GPU wrapper restrictions

## Required Checks

From repo root:

```bash
./r-pkg/rsfgseaR/cleanup
./scripts/sync_r_vendor.sh
./scripts/build_r_vendor_bundle.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
R CMD build r-pkg/rsfgseaR
R CMD check rsfgseaR_<version>.tar.gz --no-manual
```

Remove the built tarball and `rsfgseaR.Rcheck/` after validation. Do not commit
or push with any of these failing.

## Branch Workflow

Use `dev` as the active development branch.

- commit and push day-to-day work on `dev`
- let GitHub CI run on `dev`
- only merge or fast-forward `main` after `dev` is green

Avoid making routine feature commits directly on `main`.

Before running `R CMD check`, make sure the package tree does not contain built
artifacts such as:

- `r-pkg/rsfgseaR/src/entrypoint.o`
- `r-pkg/rsfgseaR/src/rsfgseaR.so`
- `r-pkg/rsfgseaR/src/rust/target/`

These can be cleaned with:

```bash
./r-pkg/rsfgseaR/cleanup
```

If you edit Rust sources after running `./scripts/sync_r_vendor.sh`, run
`./scripts/sync_r_vendor.sh` again before committing so the vendored R Rust core
stays in sync with `crates/rsfgsea`.

During normal iteration, prefer finalizing the Rust-side implementation first.
Do not repeatedly resync vendored R Rust sources or wrapper-facing generated
artifacts after every small Rust edit. Do that once the Rust changes are ready,
then run the full required verification sequence before committing.

## Editing Guidance

Good changes usually:

- preserve fgsea-compatible behavior
- reduce duplicated logic instead of adding parallel implementations
- keep library output free of unconditional `println!` noise
- keep output byte-identical when the goal is speed: compare the TSV files of the old and the new
  binary for all modes, score types, and thread counts, not only the test suite
- add tests when parser behavior, routing, or statistical semantics change

## Where To Put New Documentation

- user-facing usage: `docs/cli.md` or `docs/python.md`
- statistical behavior: `docs/algorithms.md`
- reproducibility workflows and scripts: `docs/reproducibility.md`
- current numeric audit records: `docs/evidence/`
- contributor workflow and project structure: `docs/development.md`

The root and package READMEs should summarize and link; they should not copy
large benchmark tables. Run `python3 scripts/check_docs.py` when changing the
locked Blitz stack or its evidence. Avoid hiding project knowledge only in
commit history or inline comments.

## Release Checklist

For each release:

1. bump crate and Python package versions consistently
2. rerun the full required checks
3. verify README and docs commands still match the current API
4. move the unreleased section of `CHANGELOG.md` under the new version, and update the notes in the
   READMEs that name 0.5.0 as unreleased
5. verify any changed mode semantics are reflected in `docs/algorithms.md`
6. verify script descriptions and reproducibility notes still point to the right files
