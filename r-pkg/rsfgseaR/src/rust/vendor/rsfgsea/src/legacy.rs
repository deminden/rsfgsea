//! Positional entry points kept for existing callers.
//!
//! They forward to the functions that take [`FgseaOptions`].

use crate::core::{DecorOptions, EnrichmentResult, Pathway, RankedList, ScoreType};
use crate::options::FgseaOptions;
use crate::rng_compat::RSampleKind;

pub mod fgsea {
    use super::*;
    use crate::algo::{IntoSeed, run_fgsea};

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_multilevel_with_sample_size<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm,
                multilevel: true,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_multilevel_with_sample_size_and_kind<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
        sample_kind: RSampleKind,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm,
                multilevel: true,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                sample_kind,
            },
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_simple_with_sample_size<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm,
                multilevel: false,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_simple_with_sample_size_and_kind<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
        sample_kind: RSampleKind,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm,
                multilevel: false,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                sample_kind,
            },
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        nperm: Option<usize>,
        n_perm_simple: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm: nperm.unwrap_or(n_perm_simple),
                multilevel: nperm.is_none(),
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                ..FgseaOptions::default()
            },
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_with_sample_size<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        nperm: Option<usize>,
        n_perm_simple: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm: nperm.unwrap_or(n_perm_simple),
                multilevel: nperm.is_none(),
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_fgsea` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_with_sample_size_and_kind<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        nperm: Option<usize>,
        n_perm_simple: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
        sample_kind: RSampleKind,
    ) -> Vec<EnrichmentResult> {
        run_fgsea(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm: nperm.unwrap_or(n_perm_simple),
                multilevel: nperm.is_none(),
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                sample_kind,
            },
        )
    }

    #[cfg(feature = "gpu")]
    #[deprecated(since = "0.5.0", note = "use `run_fgsea_gpu` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn run_gsea_gpu<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        score_type: ScoreType,
        gsea_param: f64,
    ) -> anyhow::Result<Vec<EnrichmentResult>> {
        crate::algo::run_fgsea_gpu(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm,
                multilevel: true,
                seed: seed.into_seed(),
                min_size,
                max_size,
                score_type,
                gsea_param,
                ..FgseaOptions::default()
            },
        )
    }

    #[cfg(feature = "gpu")]
    #[deprecated(since = "0.5.0", note = "use `run_fgsea_gpu` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn run_gsea_gpu_with_config<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
        allow_multilevel: bool,
    ) -> anyhow::Result<Vec<EnrichmentResult>> {
        crate::algo::run_fgsea_gpu(
            ranks,
            pathways,
            &FgseaOptions {
                n_perm,
                multilevel: allow_multilevel,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
        )
    }
}

pub mod decor {
    use super::*;
    use crate::algo::IntoSeed;
    use crate::decor::{DecorCache, DecorTailReliabilityOptions, run_decor};
    use anyhow::Result;

    #[deprecated(since = "0.5.0", note = "use `run_decor` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_decor_simple_with_sample_size<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        cache: &DecorCache,
        alpha: f64,
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Result<Vec<EnrichmentResult>> {
        run_decor(
            ranks,
            pathways,
            cache,
            &DecorOptions {
                alpha,
                ..DecorOptions::default()
            },
            &FgseaOptions {
                n_perm,
                multilevel: false,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
            None,
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_decor` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_decor_simple_with_options<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        cache: &DecorCache,
        options: &DecorOptions,
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Result<Vec<EnrichmentResult>> {
        run_decor(
            ranks,
            pathways,
            cache,
            options,
            &FgseaOptions {
                n_perm,
                multilevel: false,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
            None,
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_decor` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_decor_multilevel_with_sample_size<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        cache: &DecorCache,
        alpha: f64,
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Result<Vec<EnrichmentResult>> {
        run_decor(
            ranks,
            pathways,
            cache,
            &DecorOptions {
                alpha,
                ..DecorOptions::default()
            },
            &FgseaOptions {
                n_perm,
                multilevel: true,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
            None,
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_decor` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_decor_multilevel_with_options<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        cache: &DecorCache,
        options: &DecorOptions,
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
    ) -> Result<Vec<EnrichmentResult>> {
        run_decor(
            ranks,
            pathways,
            cache,
            options,
            &FgseaOptions {
                n_perm,
                multilevel: true,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
            None,
        )
    }

    #[deprecated(since = "0.5.0", note = "use `run_decor` with `FgseaOptions`")]
    #[allow(clippy::too_many_arguments)]
    pub fn fgsea_decor_multilevel_adaptive_with_options<S: IntoSeed>(
        ranks: &RankedList,
        pathways: &[Pathway],
        cache: &DecorCache,
        options: &DecorOptions,
        n_perm: usize,
        seed: S,
        min_size: usize,
        max_size: usize,
        eps: f64,
        score_type: ScoreType,
        gsea_param: f64,
        sample_size: usize,
        tail_reliability: DecorTailReliabilityOptions,
    ) -> Result<Vec<EnrichmentResult>> {
        run_decor(
            ranks,
            pathways,
            cache,
            options,
            &FgseaOptions {
                n_perm,
                multilevel: true,
                seed: seed.into_seed(),
                min_size,
                max_size,
                eps,
                score_type,
                gsea_param,
                sample_size,
                ..FgseaOptions::default()
            },
            Some(tail_reliability),
        )
    }
}
