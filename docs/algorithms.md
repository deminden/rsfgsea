# Algorithm Guide

This project exposes three user-facing GSEA tracks: decor first, classic fgsea-compatible workflows second, and native blitz third.

## Supported Execution Paths

There are five maintained CPU paths:

1. `rsfgsea-decor`
2. classic `fgsea` wrapper mode
3. classic explicit simple mode
4. classic explicit multilevel mode
5. native blitz mode

There is also one hybrid acceleration path:

6. hybrid GPU wrapper mode

## rsfgsea-decor

`rsfgsea-decor` is a decorrelation-inspired, redundancy-aware variant of preranked GSEA. It downweights pathway genes that are redundant with other genes in the same pathway, based on expression-derived correlations.

Classic mode uses:

```text
w_i = |stat_i|^gseaParam
```

The sensitive decor preset uses the `raw-rational` formula:

```text
w_i_decor = |stat_i|^gseaParam / (1 + alpha * r_i)
```

The first cache implementation computes `r_i` from the genes in each pathway that are present in the expression matrix. For `positive_mean`:

```text
r_i = mean(max(corr(i, j), 0)) over pathway genes j != i
```

For `abs_mean`, the absolute correlation is averaged instead. Gene identifiers are matched verbatim between ranks, GMT, and expression rows.

The decor cache stores derived redundancy scores, not the full pairwise correlation matrix. The transparent TSV cache includes metadata such as GMT SHA256, expression SHA256, correlation method, redundancy method, expression matrix assumptions, and row counts. `alpha` is not part of cache compatibility because it is applied at runtime.

For each pathway, observed decor ES uses each hit gene's own redundancy score. Each simple-mode permutation draws a random gene set of the same size, sorts sampled hit positions by rank, and applies the same ordered redundancy profile from the observed pathway. This keeps the pathway's redundancy burden fixed while testing ranked-position enrichment. Decor multilevel mode reuses that fixed-profile simple screen, then adaptively refines only pathways where the simple tail estimate is noisier than the decor multilevel estimate.

Decor multilevel is therefore pathway-specific in a way that classic fgsea multilevel is not. Classic multilevel groups pathways by size and samples an unweighted size-`k` null. Decor multilevel must sample random size-`k` hit profiles and score them with the pathway's fixed decor penalty vector. This is useful for preserving the decor null definition, but very broad, highly redundant GO terms can make lower-tail refinement slower and more variable than classic size-only refinement.

For final low-tail decor analyses, inspect `log2err`. If exact ranking among very small p-values matters, use a targeted reliability rerun such as CLI `--decor-tail-reliability adaptive` or a larger `sampleSize`/`nPermSimple` on the relevant subset. Do not interpret decor multilevel as fully calibrated for every biological null; it remains an empirical/statistical tail estimate whose behavior should be checked for the data type and pathway collection.

The base hit weight is always:

```text
b_i = |stat_i|^gseaParam
```

The selected preset converts raw redundancy `r_i` to a non-negative penalty:

- `raw-rational`: `1 / (1 + alpha * r)`
- `exp-scaled`: `exp(-alpha * r_scaled)` with median scaling
- `threshold-rational`: `1 / (1 + alpha * max(0, r - tau))`

The public presets are:

- `sensitive`: `raw-rational`, `alpha=22`
- `balanced`: `threshold-rational`, `tau=0.04`, `alpha=60`
- `specific`: `threshold-rational`, `tau=0.05`, `alpha=65`
- `strict`: `exp-scaled`, target median penalty `0.10`

For users who want a single high-level knob, `decor-stringency` maps onto this same calibrated preset ladder: `0 <= x < 35` selects `sensitive`, `35 <= x < 65` selects `balanced`, `65 <= x < 85` selects `specific`, and `85 <= x <= 100` selects `strict`. It autoswitches formula families by preset rather than interpolating unvalidated formula parameters.

Because GSEA hit increments are normalized by total hit weight, a uniform multiplicative penalty across all hits in one pathway cancels out in the observed ES walk. Presets mainly affect ES through relative differences among genes within a pathway. Pathway-wide redundancy burden is handled by the decor permutation calibration rather than by expecting uniform scaling to change observed ES.

Current limitations:

- decor is CPU-only; GPU decor is rejected
- decor multilevel is a decor-specific adaptive tail estimator rather than an R `fgseaMultilevel` parity target
- Pearson expression correlation is implemented; Spearman is reserved
- decor does not perform covariance whitening and does not fully decorrelate expression
- decor does not implement cameraPR or CorrSEA

## Classic fgsea-Compatible Modes

### Wrapper Mode

Wrapper mode is the closest match to how users normally call R `fgsea`.

Behavior:

- compute observed ES for each pathway using fgsea-compatible scoring
- run simple-stage permutations
- estimate NES and an initial p-value
- refine only the pathways that benefit from multilevel estimation

If `nperm` is provided, wrapper mode becomes simple mode.

### Simple Mode

Simple mode uses a fixed number of permutations for every tested pathway.

Use it when:

- you want predictable runtime
- you do not need very small p-values
- you are reproducing an analysis that used a fixed number of permutations

Limit:

- the p-value is `(extreme permutations + 1) / (permutations of the same sign + 1)`, so it cannot fall
  below about `1 / (n_perm + 1)`, however strong the enrichment is
- with 1,000 permutations, every strongly enriched pathway gets a p-value near 0.001 to 0.002, and the
  adjusted p-values are limited in the same way

Multilevel is the default in every interface. Simple mode runs only when you ask for it: `--mode simple`
or `--nperm` in the CLI, `mode="simple"` or `nperm` in Python and R, `fgseaSimple()` in R, and
`multilevel: false` in Rust. The deprecated Rust functions keep what they did: `fgsea` with `Some(nperm)`
runs simple mode.

Switching between the two changes p-values, adjusted p-values and which pathways pass a cutoff. Name the
mode when you publish, and keep the mode when you need to reproduce published numbers.

### Multilevel Mode

Multilevel mode uses adaptive estimation to resolve small p-values more efficiently than brute-force fixed permutations.

Use it when:

- you care about tail probabilities
- wrapper mode would likely refine many significant pathways anyway

Key parameter:

- `sampleSize`

This is the multilevel sampling parameter and should stay aligned across comparisons if you care about parity.

### Genes With Zero Scores

A gene set is scored by the share of `|score|^gseaParam` that its genes add at each step. If all its genes
have a score of zero, that sum is zero and the share is undefined. `rsfgsea` then counts all genes of the
set equally, which is what they tend to when equal scores shrink to zero. The same rule holds for the
observed score, the simple stage and the multilevel stage, on CPU and GPU. Multilevel scales scores to
integers, so a score far smaller than the others also becomes zero there.

R `fgsea` uses the same rule for the observed score and the simple stage, but not in its multilevel stage.
There a zero-sum set compares as equal to every other set, so the order is not consistent and the p-values
depend on how the sort meets those sets. This was checked with `fgsea` 1.38.0 (Bioconductor 3.23, R 4.6.2)
and seeds 1 to 200. Median p-values of a pathway with the top 3 of 100 genes, `nPermSimple=100`:

| Ranked list | Exact | `rsfgsea` 0.5.1 | R `fgsea` 1.38.0 |
| :--- | ---: | ---: | ---: |
| 100 distinct scores, none zero | 1.22e-5 | 1.27e-5 | 1.27e-5 |
| 47 scores of 7000, 53 zeros | 0.0104 | 0.0104 | 0.294 |
| 20 to 1, then 80 zeros | 0.0324 | 0.0308 | 1 |
| 5 scores near 1e12, 95 below 1 | 0.0539 | 0.0529 | 1 |

The first list gives the same p-value as R for every seed. P-values can differ from R only when a random set
of the pathway's size can have only zero scores after scaling. That needs at least as many such genes as the
pathway has, and it is likely only for small pathways or lists that are mostly zeros. ES and NES are the same
as in R in all four cases.

## Blitz Mode

Blitz mode is a native Rust implementation of the `blitzgsea.gsea()` preranked
workflow, targeting the exact stack in `reference/blitz/uv.lock`. It has its
own mode-aware defaults: `permutations=1000`, `anchors=40`, `min_size=5`,
`max_size=4000`, `processes=4`, `symmetric=false`, `seed=0`, `center=true`,
`accuracy=40`, and `deep_accuracy=50`. `accuracy` is retained for upstream
interface compatibility; the native normal-tail calculation does not currently
vary with it. `deep_accuracy` controls the extreme-tail high-precision fallback.

The implementation follows blitz preprocessing:

- sort the signature by descending score
- keep the first duplicate gene after sorting
- optionally center signature scores
- intersect pathway genes with the signature universe
- score with blitz leading-edge semantics

Blitz mode is intentionally separate from decor and classic fgsea-compatible modes. Library callers reuse native null-model fits for repeated identical calls through an in-process signature cache; one-shot CLI runs leave that cache off unless explicitly requested. It rejects `gpu`, decor mode, fixed `nperm`, non-`std` score types, and `gseaParam` values other than `1.0`. Result columns keep the rsfgsea shape: `pval` is the blitz p-value, `padj` is BH/FDR, and `log2err` is missing.

The deep-tail compatibility path reproduces the requested-precision cancellation behavior of the pinned `blitzgsea`/mpmath reference. This makes reported NES and p-values match Blitz at floating-point scale; it should be understood as reference parity, not as a claim that the requested-precision value is a more accurate mathematical gamma tail.

## Score Types

`std`

- two-sided selection
- chooses the larger absolute deviation

`pos`

- positive enrichment only

`neg`

- negative enrichment only

## ES, NES, And `log2err`

`ES`

- observed enrichment score for the pathway

`NES`

- normalized enrichment score using same-tail null means

`log2err`

- uncertainty estimate for the p-value
- most relevant in multilevel-refined outputs

## Hybrid GPU Path

The GPU implementation is intentionally hybrid.

What runs on GPU:

- null generation for simple-stage screening
- batched ES screening

What stays on CPU:

- parity-sensitive multilevel refinement
- final statistical decisions that depend on the CPU multilevel kernel

This design keeps the expensive wide screening work on GPU without replacing the parity-focused multilevel implementation.

## Determinism And Parity

The project aims at fgsea-compatible behavior, not a different statistical interpretation.

The important consequences are:

- RNG behavior matters
- score preparation matters
- wrapper/simple/multilevel routing matters
- thread-count changes should not change the intended statistical path

If you change any of those, parity tests are the first thing to revisit.

## How The Implementation Stays Fast And Exact

Speed work must not change results. Each shortcut below gives the same bits as the direct
calculation, or falls back to it.

- **Multilevel sampling** accepts a swap when the sample still scores above the level's bound. Scores
  are compared as integers against one limit per proposal. A position that passed before is checked
  first and usually settles the proposal without a scan.
- **Decor multilevel sampling** updates the running sums only where a swap changed them. The updated
  score decides only when it is further from the bound than the possible rounding error. Closer calls
  use the full score.
- **Permutations** are drawn serially from one random stream and scored in parallel, so the output
  does not depend on the number of workers.
- **Blitz calibration** consumes random numbers exactly like NumPy. Long runs of equal additions
  between hits are taken in one step while every addition would round the same way.

`RSFGSEA_FAST_NONEXACT_SIMPLE=1` gives each chunk of permutations its own random stream. It is meant
for scaling studies only: its results do not match fgsea draw for draw.

Current compatibility note:

- upstream `fgsea` has a user-visible single-pathway simple-stage RNG quirk
- `rsfgsea` currently preserves that behavior for strict parity with the
  released upstream package
- if upstream `fgsea` fixes the quirk, `rsfgsea` should follow that fix rather
  than preserving the old branch-specific RNG behavior indefinitely
