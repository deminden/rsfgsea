//! One run description shared by the CLI and the Python and R packages.
//!
//! A frontend fills in a [`GseaRequest`], calls [`GseaRequest::validate`] and
//! then [`GseaRequest::run`]. Only the spelling of option names in error
//! messages differs between frontends, see [`Frontend`].

use crate::algo::run_fgsea;
use crate::blitz::fgsea_blitz_with_options;
use crate::core::{
    BlitzOptions, DecorOptions, DecorPreset, DecorPresetResolution, DecorStringencyResolution,
    EnrichmentMethod, EnrichmentResult, Pathway, RankedList, ScoreType,
};
use crate::decor::{
    DecorCache, DecorCacheStatus, DecorTailReliabilityOptions, ensure_decor_cache_for_paths,
    run_decor,
};
use crate::keyword::keyword_enum;
use crate::options::FgseaOptions;
use crate::rng_compat::RSampleKind;
use anyhow::{Context, Result, anyhow};
use std::path::Path;

const BLITZ_DEFAULT_MIN_SIZE: usize = 5;
const BLITZ_DEFAULT_MAX_SIZE: usize = 4000;
const BLITZ_DEFAULT_PROCESSES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceMode {
    /// fgsea's wrapper: multilevel unless `nperm` is given.
    Fgsea,
    Multilevel,
    Simple,
    Blitz,
}

keyword_enum!(InterfaceMode as "mode" {
    Fgsea = "fgsea",
    Multilevel = "multilevel",
    Simple = "simple",
    Blitz = "blitz",
});

/// Who is asking. Decides how option names are spelled in error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frontend {
    Cli,
    Python,
    R,
}

impl Frontend {
    /// Spell an option name the way this frontend's users type it.
    pub fn option(self, name: &str) -> String {
        match self {
            Self::Cli => format!("--{}", name.replace('_', "-")),
            Self::Python => name.to_string(),
            Self::R => name.replace('_', "."),
        }
    }

    /// Spell an option together with the value it is set to.
    pub fn setting(self, name: &str, value: &str) -> String {
        let name = self.option(name);
        match self {
            Self::Cli => format!("{name} {value}"),
            Self::Python => format!("{name}='{value}'"),
            Self::R => format!("{name} = '{value}'"),
        }
    }

    fn gsea_param_one(self) -> &'static str {
        match self {
            Self::Cli => "--gseaParam 1",
            Self::Python => "gseaParam=1.0",
            Self::R => "gseaParam = 1",
        }
    }

    fn gpu_not_built(self) -> &'static str {
        match self {
            Self::Cli => "--gpu requires building the CLI with --features gpu.",
            Self::Python => "gpu=True requires building rsfgseapy with the 'gpu' feature.",
            Self::R => {
                "GPU support is not enabled in this rsfgseaR build. Reinstall with RSFGSEAR_ENABLE_GPU=1 to enable it."
            }
        }
    }
}

/// Why a request cannot run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestError {
    /// The options are invalid or do not go together.
    Invalid(String),
    /// The request needs the `gpu` feature, which this build lacks.
    GpuNotBuilt(&'static str),
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::GpuNotBuilt(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for RequestError {}

impl From<RequestError> for String {
    fn from(error: RequestError) -> Self {
        error.to_string()
    }
}

/// Everything a frontend can ask for in one GSEA run.
#[derive(Debug, Clone)]
pub struct GseaRequest {
    pub mode: InterfaceMode,
    pub method: EnrichmentMethod,
    pub gpu: bool,
    /// Worker count. Zero keeps the default. Frontends set up the thread pool.
    pub nproc: usize,
    /// Simple-stage permutations, or permutations per Blitz anchor.
    pub n_perm_simple: usize,
    /// fgseaSimple permutations. Setting it turns `fgsea` mode into simple mode.
    pub nperm: Option<usize>,
    pub seed: Option<u64>,
    pub min_size: Option<usize>,
    pub max_size: Option<usize>,
    pub eps: f64,
    pub score_type: ScoreType,
    pub gsea_param: f64,
    pub sample_size: usize,
    pub sample_kind: RSampleKind,
    pub decor: DecorOptions,
    pub decor_tail: Option<DecorTailReliabilityOptions>,
    /// Blitz-only settings. Sizes, seed, permutations and workers come from the
    /// shared fields above, see [`GseaRequest::blitz_options`].
    pub blitz: BlitzOptions,
}

impl Default for GseaRequest {
    fn default() -> Self {
        let run = FgseaOptions::default();
        Self {
            mode: InterfaceMode::Fgsea,
            method: EnrichmentMethod::Classic,
            gpu: false,
            nproc: 0,
            n_perm_simple: run.n_perm,
            nperm: None,
            seed: None,
            min_size: None,
            max_size: None,
            eps: run.eps,
            score_type: run.score_type,
            gsea_param: run.gsea_param,
            sample_size: run.sample_size,
            sample_kind: run.sample_kind,
            decor: DecorOptions::default(),
            decor_tail: None,
            blitz: BlitzOptions::default(),
        }
    }
}

impl GseaRequest {
    /// Check the options before any data is read.
    pub fn validate(&self, frontend: Frontend) -> Result<(), RequestError> {
        self.check_options(frontend)
            .map_err(RequestError::Invalid)?;
        if self.gpu {
            if !cfg!(feature = "gpu") {
                return Err(RequestError::GpuNotBuilt(frontend.gpu_not_built()));
            }
            if frontend != Frontend::Python && self.mode != InterfaceMode::Fgsea {
                return Err(RequestError::Invalid(format!(
                    "{} currently supports only {}.",
                    frontend.option("gpu"),
                    frontend.setting("mode", "fgsea")
                )));
            }
        }
        Ok(())
    }

    fn check_options(&self, frontend: Frontend) -> Result<(), String> {
        let option = |name| frontend.option(name);
        let setting = |name, value| frontend.setting(name, value);
        let is_decor = self.method == EnrichmentMethod::Decor;

        if self.sample_size == 0 {
            return Err(format!("{} must be greater than 0.", option("sampleSize")));
        }
        if self.min_size == Some(0) {
            return Err(format!("{} must be greater than 0.", option("minSize")));
        }
        if self.blitz.anchors == 0 || self.blitz.accuracy == 0 || self.blitz.deep_accuracy == 0 {
            return Err(format!(
                "{}, {}, and {} must be greater than 0.",
                option("blitz_anchors"),
                option("blitz_accuracy"),
                option("blitz_deep_accuracy")
            ));
        }

        if self.mode == InterfaceMode::Blitz {
            let blitz = setting("mode", "blitz");
            if self.gpu {
                return Err(format!("{} is not supported with {blitz}.", option("gpu")));
            }
            if is_decor {
                let classic = setting("method", "classic");
                return Err(format!("{blitz} supports only {classic}."));
            }
            if self.nperm.is_some() {
                return Err(format!(
                    "{} is not supported with {blitz}.",
                    option("nperm")
                ));
            }
            if self.score_type != ScoreType::Std {
                let std = setting("scoreType", "std");
                return Err(format!("{blitz} supports only {std}."));
            }
            if (self.gsea_param - 1.0).abs() > f64::EPSILON {
                let one = frontend.gsea_param_one();
                return Err(format!("{blitz} supports only {one}."));
            }
        }

        // The Python package has always ignored nperm in classic CPU multilevel runs.
        let nperm_ignored = frontend == Frontend::Python && !self.gpu && !is_decor;
        if self.mode == InterfaceMode::Multilevel && self.nperm.is_some() && !nperm_ignored {
            return Err(format!(
                "{} is only valid with {} or {}.",
                option("nperm"),
                setting("mode", "fgsea"),
                setting("mode", "simple")
            ));
        }

        self.check_decor_numbers(frontend)?;
        if is_decor {
            let decor = setting("method", "decor");
            if self.gpu {
                return Err(format!(
                    "decor supports CPU execution only; {} is not supported with {decor}.",
                    option("gpu")
                ));
            }
            if self.decor.cache_path.is_none() {
                return Err(format!("{decor} requires {}.", option("decor_cache")));
            }
        }
        Ok(())
    }

    fn check_decor_numbers(&self, frontend: Frontend) -> Result<(), String> {
        let decor = &self.decor;
        let at_least_zero = |v: f64| v.is_finite() && v >= 0.0;
        let fraction = |v: f64| (0.0..1.0).contains(&v);
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let checks = [
            ("decor_alpha", at_least_zero(decor.alpha), ">= 0"),
            ("decor_gamma", at_least_zero(decor.gamma), ">= 0"),
            (
                "decor_threshold",
                fraction(decor.threshold_tau),
                ">= 0 and < 1",
            ),
            (
                "decor_penalty_floor",
                fraction(decor.penalty_floor),
                ">= 0 and < 1",
            ),
            ("decor_scale_epsilon", positive(decor.scale_epsilon), "> 0"),
        ];
        match checks.into_iter().find(|(_, ok, _)| !ok) {
            Some((name, _, range)) => Err(format!(
                "{} must be a finite numeric value {range}.",
                frontend.option(name)
            )),
            None => Ok(()),
        }
    }

    /// Whether small p-values are refined with the multilevel algorithm.
    pub fn uses_multilevel(&self) -> bool {
        match self.mode {
            InterfaceMode::Multilevel => true,
            InterfaceMode::Fgsea => self.nperm.is_none(),
            InterfaceMode::Simple | InterfaceMode::Blitz => false,
        }
    }

    pub fn fgsea_options(&self) -> FgseaOptions {
        let multilevel = self.uses_multilevel();
        FgseaOptions {
            n_perm: if multilevel {
                self.n_perm_simple
            } else {
                self.nperm.unwrap_or(self.n_perm_simple)
            },
            multilevel,
            seed: self.seed,
            min_size: self.min_size.unwrap_or(1),
            max_size: self.max_size.unwrap_or(usize::MAX),
            eps: self.eps,
            score_type: self.score_type,
            gsea_param: self.gsea_param,
            sample_size: self.sample_size,
            sample_kind: self.sample_kind,
        }
    }

    pub fn blitz_options(&self) -> BlitzOptions {
        BlitzOptions {
            permutations: self.n_perm_simple,
            min_size: self.min_size.unwrap_or(BLITZ_DEFAULT_MIN_SIZE),
            max_size: self.max_size.unwrap_or(BLITZ_DEFAULT_MAX_SIZE),
            processes: if self.nproc > 0 {
                self.nproc
            } else {
                BLITZ_DEFAULT_PROCESSES
            },
            seed: self.seed.unwrap_or(0),
            ..self.blitz.clone()
        }
    }

    /// Open or build the decor cache. Returns `None` for other methods.
    pub fn load_decor_cache(
        &self,
        pathways: &[Pathway],
        gmt_path: &Path,
    ) -> Result<Option<(DecorCache, DecorCacheStatus)>> {
        if self.method != EnrichmentMethod::Decor {
            return Ok(None);
        }
        let has_header = self.decor.expression_has_header;
        ensure_decor_cache_for_paths(pathways, gmt_path, &self.decor, has_header).map(Some)
    }

    /// Run the request. Decor runs need the cache from [`Self::load_decor_cache`].
    pub fn run(
        &self,
        ranks: &RankedList,
        pathways: &[Pathway],
        decor_cache: Option<&DecorCache>,
    ) -> Result<Vec<EnrichmentResult>> {
        ranks.check(self.gsea_param).map_err(anyhow::Error::msg)?;
        if self.mode == InterfaceMode::Blitz {
            return fgsea_blitz_with_options(ranks, pathways, &self.blitz_options());
        }
        let options = self.fgsea_options();
        if self.method == EnrichmentMethod::Decor {
            let cache = decor_cache.context("decor runs need a loaded decor cache")?;
            let tail = self.decor_tail;
            return run_decor(ranks, pathways, cache, &self.decor, &options, tail);
        }
        if self.gpu {
            return run_on_gpu(ranks, pathways, &options);
        }
        Ok(run_fgsea(ranks, pathways, &options))
    }

    /// Load the decor cache if one is needed, then run.
    pub fn run_from_gmt(
        &self,
        ranks: &RankedList,
        pathways: &[Pathway],
        gmt_path: &Path,
    ) -> Result<Vec<EnrichmentResult>> {
        let cache = self.load_decor_cache(pathways, gmt_path)?;
        self.run(ranks, pathways, cache.as_ref().map(|(cache, _)| cache))
    }
}

#[cfg(feature = "gpu")]
fn run_on_gpu(
    ranks: &RankedList,
    pathways: &[Pathway],
    options: &FgseaOptions,
) -> Result<Vec<EnrichmentResult>> {
    crate::algo::run_fgsea_gpu(ranks, pathways, options)
        .map_err(|err| anyhow!("GPU execution failed: {err}"))
}

#[cfg(not(feature = "gpu"))]
fn run_on_gpu(
    _ranks: &RankedList,
    _pathways: &[Pathway],
    _options: &FgseaOptions,
) -> Result<Vec<EnrichmentResult>> {
    Err(anyhow!("this build of rsfgsea has no GPU support"))
}

/// How a preset or stringency choice was turned into formula settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecorTuning {
    pub preset: DecorPresetResolution,
    pub stringency: Option<DecorStringencyResolution>,
}

/// Apply either a named preset or a 0-100 stringency. Defaults to `balanced`.
pub fn apply_decor_tuning(
    options: &mut DecorOptions,
    preset: Option<DecorPreset>,
    stringency: Option<f64>,
    frontend: Frontend,
) -> Result<DecorTuning, String> {
    match (preset, stringency) {
        (Some(_), Some(_)) => Err(format!(
            "Use either {} or {}, not both.",
            frontend.option("decor_preset"),
            frontend.option("decor_stringency")
        )),
        (None, Some(value)) => {
            let resolved = options.apply_stringency(value)?;
            Ok(DecorTuning {
                preset: resolved.preset_resolution,
                stringency: Some(resolved),
            })
        }
        (preset, None) => Ok(DecorTuning {
            preset: options.apply_preset(preset.unwrap_or(DecorPreset::Balanced)),
            stringency: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(mode: InterfaceMode) -> GseaRequest {
        GseaRequest {
            mode,
            ..GseaRequest::default()
        }
    }

    fn message(request: &GseaRequest, frontend: Frontend) -> String {
        request.validate(frontend).unwrap_err().to_string()
    }

    #[test]
    fn modes_resolve_to_permutations_and_refinement() {
        let cases = [
            (InterfaceMode::Fgsea, None, 1000, true),
            (InterfaceMode::Fgsea, Some(250), 250, false),
            (InterfaceMode::Simple, None, 1000, false),
            (InterfaceMode::Simple, Some(250), 250, false),
            (InterfaceMode::Multilevel, None, 1000, true),
        ];
        for (mode, nperm, n_perm, multilevel) in cases {
            let options = GseaRequest {
                nperm,
                ..request(mode)
            }
            .fgsea_options();
            assert_eq!(
                (options.n_perm, options.multilevel),
                (n_perm, multilevel),
                "{mode} {nperm:?}"
            );
        }
    }

    #[test]
    fn defaults_are_multilevel_for_every_method() {
        assert!(FgseaOptions::default().multilevel);
        for method in [EnrichmentMethod::Classic, EnrichmentMethod::Decor] {
            for gpu in [false, true] {
                let request = GseaRequest {
                    method,
                    gpu,
                    ..GseaRequest::default()
                };
                assert!(request.fgsea_options().multilevel, "{method} gpu {gpu}");
            }
        }
    }

    #[test]
    fn scores_that_cannot_be_ranked_are_rejected() {
        let genes = || vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let requests = [
            request(InterfaceMode::Fgsea),
            request(InterfaceMode::Simple),
            request(InterfaceMode::Blitz),
        ];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let ranks = RankedList::new(genes(), vec![1.0, bad, -1.0]);
            for request in &requests {
                let error = request.run(&ranks, &[], None).unwrap_err().to_string();
                assert_eq!(error, "ranking scores must be finite.");
            }
        }
        let ranks = RankedList::new(genes(), vec![1e200, 1.0, -1.0]);
        let squared = GseaRequest {
            gsea_param: 2.0,
            ..GseaRequest::default()
        };
        let error = squared.run(&ranks, &[], None).unwrap_err().to_string();
        assert!(error.contains("too large or too small"), "{error}");
        assert!(GseaRequest::default().run(&ranks, &[], None).is_ok());
    }

    #[test]
    fn blitz_takes_shared_settings_and_its_own_size_defaults() {
        let mut req = request(InterfaceMode::Blitz);
        let options = req.blitz_options();
        assert_eq!((options.min_size, options.max_size), (5, 4000));
        assert_eq!((options.processes, options.seed), (4, 0));
        req.nproc = 2;
        req.seed = Some(9);
        req.min_size = Some(10);
        let options = req.blitz_options();
        assert_eq!(
            (options.processes, options.seed, options.min_size),
            (2, 9, 10)
        );
    }

    #[test]
    fn blitz_conflicts_use_each_frontends_spelling() {
        let mut req = request(InterfaceMode::Blitz);
        req.score_type = ScoreType::Pos;
        assert_eq!(
            message(&req, Frontend::Cli),
            "--mode blitz supports only --scoreType std."
        );
        assert_eq!(
            message(&req, Frontend::Python),
            "mode='blitz' supports only scoreType='std'."
        );
        assert_eq!(
            message(&req, Frontend::R),
            "mode = 'blitz' supports only scoreType = 'std'."
        );
        req.nperm = Some(100);
        assert_eq!(
            message(&req, Frontend::Python),
            "nperm is not supported with mode='blitz'."
        );
        req.gpu = true;
        assert_eq!(
            message(&req, Frontend::Python),
            "gpu is not supported with mode='blitz'."
        );
    }

    #[test]
    fn nperm_is_rejected_in_multilevel_mode() {
        let mut req = request(InterfaceMode::Multilevel);
        req.nperm = Some(250);
        assert_eq!(
            message(&req, Frontend::Cli),
            "--nperm is only valid with --mode fgsea or --mode simple."
        );
        assert!(req.validate(Frontend::Python).is_ok());
        req.gpu = true;
        assert_eq!(
            message(&req, Frontend::Python),
            "nperm is only valid with mode='fgsea' or mode='simple'."
        );
    }

    #[test]
    fn decor_needs_a_cache_and_valid_numbers() {
        let mut req = request(InterfaceMode::Fgsea);
        req.method = EnrichmentMethod::Decor;
        assert_eq!(
            message(&req, Frontend::R),
            "method = 'decor' requires decor.cache."
        );
        req.decor.threshold_tau = 1.0;
        assert_eq!(
            message(&req, Frontend::R),
            "decor.threshold must be a finite numeric value >= 0 and < 1."
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_runs_only_in_fgsea_mode_outside_python() {
        let mut req = request(InterfaceMode::Fgsea);
        req.gpu = true;
        assert!(req.validate(Frontend::Cli).is_ok());
        req.mode = InterfaceMode::Simple;
        assert_eq!(
            message(&req, Frontend::Cli),
            "--gpu currently supports only --mode fgsea."
        );
        assert!(req.validate(Frontend::Python).is_ok());
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn gpu_without_the_feature_is_reported_separately() {
        let mut req = request(InterfaceMode::Fgsea);
        req.gpu = true;
        assert!(matches!(
            req.validate(Frontend::Cli),
            Err(RequestError::GpuNotBuilt(_))
        ));
    }

    #[test]
    fn preset_and_stringency_are_exclusive() {
        let mut options = DecorOptions::default();
        let both = Some(DecorPreset::Strict);
        let err = apply_decor_tuning(&mut options, both, Some(50.0), Frontend::Cli).unwrap_err();
        assert_eq!(
            err,
            "Use either --decor-preset or --decor-stringency, not both."
        );
        let tuning = apply_decor_tuning(&mut options, None, None, Frontend::Cli).unwrap();
        assert_eq!(tuning.preset.preset, DecorPreset::Balanced);
    }
}
