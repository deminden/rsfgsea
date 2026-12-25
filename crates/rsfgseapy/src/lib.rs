use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use pyo3::{IntoPyObjectExt, Py};
use rsfgsea::prelude::*;
use std::collections::HashMap;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::str::FromStr;

const FRONTEND: Frontend = Frontend::Python;

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn runtime_error(error: impl Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn parse<T: Keyword>(name: &str, value: &str) -> PyResult<T> {
    T::parse_as(name, value).map_err(value_error)
}

/// Gene scores in the order of the Python dict, which decides between tied genes.
struct Ranks(RankedList);

impl<'py> FromPyObject<'_, 'py> for Ranks {
    type Error = PyErr;

    fn extract(ranks: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let ranks = ranks.cast::<PyDict>()?;
        let mut genes = Vec::with_capacity(ranks.len());
        let mut scores = Vec::with_capacity(ranks.len());
        for (gene, score) in ranks.iter() {
            genes.push(gene.extract()?);
            let score: f64 = score.extract()?;
            if !score.is_finite() {
                return Err(value_error("ranks scores must be finite."));
            }
            scores.push(score);
        }
        Ok(Self(RankedList::new(genes, scores)))
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(non_snake_case)]
#[pyfunction]
#[pyo3(signature = (ranks, gmt_path, nPermSimple=1000, seed=None, nproc=0, minSize=None, maxSize=None, eps=1e-50, scoreType="std", gseaParam=1.0, mode="fgsea", nperm=None, sampleSize=101, gpu=false, method="classic", decor_cache=None, decor_expression=None, decor_preset=None, decor_stringency=None, decor_weight_formula=None, decor_alpha=None, decor_threshold=None, decor_gamma=None, decor_penalty_floor=None, decor_scale_epsilon=1e-12, decor_cache_mode="auto", decor_correlation="pearson", decor_redundancy="positive_mean", blitz_anchors=40, blitz_symmetric=false, blitz_center=true, blitz_accuracy=40, blitz_deep_accuracy=50, blitz_signature_cache=true))]
fn run_gsea_py(
    py: Python<'_>,
    ranks: Ranks,
    gmt_path: String,
    nPermSimple: usize,
    seed: Option<u64>,
    nproc: usize,
    minSize: Option<usize>,
    maxSize: Option<usize>,
    eps: f64,
    scoreType: &str,
    gseaParam: f64,
    mode: &str,
    nperm: Option<usize>,
    sampleSize: usize,
    gpu: bool,
    method: &str,
    decor_cache: Option<String>,
    decor_expression: Option<String>,
    decor_preset: Option<&str>,
    decor_stringency: Option<f64>,
    decor_weight_formula: Option<&str>,
    decor_alpha: Option<f64>,
    decor_threshold: Option<f64>,
    decor_gamma: Option<f64>,
    decor_penalty_floor: Option<f64>,
    decor_scale_epsilon: f64,
    decor_cache_mode: &str,
    decor_correlation: &str,
    decor_redundancy: &str,
    blitz_anchors: usize,
    blitz_symmetric: bool,
    blitz_center: bool,
    blitz_accuracy: usize,
    blitz_deep_accuracy: usize,
    blitz_signature_cache: bool,
) -> PyResult<Vec<HashMap<String, Py<PyAny>>>> {
    let method = parse("method", method)?;
    let mut decor = DecorOptions::default();
    if method == EnrichmentMethod::Decor {
        let preset = decor_preset
            .map(DecorPreset::from_str)
            .transpose()
            .map_err(value_error)?;
        apply_decor_tuning(&mut decor, preset, decor_stringency, FRONTEND).map_err(value_error)?;
        if let Some(formula) = decor_weight_formula {
            decor.weight_formula = formula.parse().map_err(value_error)?;
        }
        decor.alpha = decor_alpha.unwrap_or(decor.alpha);
        decor.threshold_tau = decor_threshold.unwrap_or(decor.threshold_tau);
        decor.gamma = decor_gamma.unwrap_or(decor.gamma);
        decor.penalty_floor = decor_penalty_floor.unwrap_or(decor.penalty_floor);
        decor.scale_epsilon = decor_scale_epsilon;
        decor.cache_path = decor_cache.map(PathBuf::from);
        decor.expression_path = decor_expression.map(PathBuf::from);
        decor.cache_mode = parse("decor_cache_mode", decor_cache_mode)?;
        decor.correlation = parse("decor_correlation", decor_correlation)?;
        decor.redundancy = parse("decor_redundancy", decor_redundancy)?;
    } else if decor_cache.is_some() || decor_expression.is_some() {
        return Err(value_error("decor arguments require method='decor'."));
    }

    let request = GseaRequest {
        mode: parse("mode", mode)?,
        method,
        gpu,
        nproc,
        n_perm_simple: nPermSimple,
        nperm,
        seed,
        min_size: minSize,
        max_size: maxSize,
        eps,
        score_type: parse("scoreType", scoreType)?,
        gsea_param: gseaParam,
        sample_size: sampleSize,
        sample_kind: RSampleKind::Rejection,
        decor,
        decor_tail: None,
        blitz: BlitzOptions {
            anchors: blitz_anchors,
            symmetric: blitz_symmetric,
            center: blitz_center,
            accuracy: blitz_accuracy,
            deep_accuracy: blitz_deep_accuracy,
            signature_cache: blitz_signature_cache,
            ..BlitzOptions::default()
        },
    };
    request.validate(FRONTEND).map_err(|error| match error {
        RequestError::Invalid(message) => value_error(message),
        RequestError::GpuNotBuilt(message) => runtime_error(message),
    })?;

    if nproc > 0 {
        // The global pool can be sized only once per process; later calls keep it.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(nproc)
            .build_global();
    }
    let Ranks(ranks) = ranks;
    let pathways = read_gmt(&gmt_path)
        .map_err(|e| PyIOError::new_err(e.to_string()))?
        .pathways;
    let results = request
        .run_from_gmt(&ranks, &pathways, Path::new(&gmt_path))
        .map_err(runtime_error)?;
    results_to_py(py, results)
}

fn results_to_py(
    py: Python<'_>,
    results: Vec<EnrichmentResult>,
) -> PyResult<Vec<HashMap<String, Py<PyAny>>>> {
    results
        .into_iter()
        .map(|row| {
            let columns = [
                ("pathway", row.pathway_name.into_py_any(py)?),
                ("size", row.size.into_py_any(py)?),
                ("es", row.es.into_py_any(py)?),
                ("nes", row.nes.into_py_any(py)?),
                ("pval", row.p_value.into_py_any(py)?),
                ("padj", row.padj.into_py_any(py)?),
                ("log2err", row.log2err.into_py_any(py)?),
                ("leading_edge", row.leading_edge.into_py_any(py)?),
            ];
            Ok(columns
                .into_iter()
                .map(|(name, value)| (name.to_string(), value))
                .collect())
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
#[allow(non_snake_case)]
#[pyfunction]
#[pyo3(signature = (ranks, pathway_genes, output_path, pathway_name="pathway", scoreType="std", gseaParam=1.0, width_inches=3.0, height_inches=2.2, dpi=300, transparent_background=false, title=None))]
fn write_enrichment_plot_png_py(
    ranks: Ranks,
    pathway_genes: Vec<String>,
    output_path: String,
    pathway_name: &str,
    scoreType: &str,
    gseaParam: f64,
    width_inches: f64,
    height_inches: f64,
    dpi: u32,
    transparent_background: bool,
    title: Option<String>,
) -> PyResult<()> {
    let score_type = parse("scoreType", scoreType)?;
    let Ranks(ranks) = ranks;
    let pathway = Pathway {
        name: pathway_name.to_string(),
        description: None,
        genes: pathway_genes,
    };

    write_enrichment_plot_png(
        &ranks,
        &pathway,
        output_path,
        score_type,
        gseaParam,
        &EnrichmentPlotOptions {
            width_inches,
            height_inches,
            dpi,
            transparent_background,
            title,
        },
    )
    .map_err(runtime_error)
}

#[allow(clippy::too_many_arguments)]
#[allow(non_snake_case)]
#[pyfunction]
#[pyo3(signature = (ranks, pathways, results, output_path, gseaParam=1.0, width_inches=5.6, height_inches=None, dpi=300, transparent_background=false))]
fn write_gsea_table_plot_png_py(
    py: Python<'_>,
    ranks: Ranks,
    pathways: Vec<(String, Vec<String>)>,
    results: Vec<HashMap<String, Py<PyAny>>>,
    output_path: String,
    gseaParam: f64,
    width_inches: f64,
    height_inches: Option<f64>,
    dpi: u32,
    transparent_background: bool,
) -> PyResult<()> {
    let Ranks(ranks) = ranks;

    let pathways: Vec<Pathway> = pathways
        .into_iter()
        .map(|(name, genes)| Pathway {
            name,
            description: None,
            genes,
        })
        .collect();
    let results = parse_results_for_plot_py(py, results)?;

    write_gsea_table_plot_png(
        &ranks,
        &pathways,
        &results,
        output_path,
        gseaParam,
        &GseaTablePlotOptions {
            width_inches,
            height_inches,
            dpi,
            transparent_background,
        },
    )
    .map_err(runtime_error)
}

fn parse_results_for_plot_py(
    py: Python<'_>,
    results: Vec<HashMap<String, Py<PyAny>>>,
) -> PyResult<Vec<EnrichmentResult>> {
    let mut parsed = Vec::with_capacity(results.len());
    for row in results {
        let pathway_name = extract_required_py_string(py, &row, "pathway")?;
        let nes = extract_required_py_f64(py, &row, "nes")?;
        let pval = extract_required_py_f64(py, &row, "pval")?;
        let padj = extract_required_py_f64(py, &row, "padj")?;
        parsed.push(EnrichmentResult {
            pathway_name,
            size: 0,
            es: 0.0,
            nes: Some(nes),
            p_value: pval,
            padj: Some(padj),
            log2err: None,
            leading_edge: Vec::new(),
        });
    }
    Ok(parsed)
}

fn extract_required_py_string(
    py: Python<'_>,
    row: &HashMap<String, Py<PyAny>>,
    key: &str,
) -> PyResult<String> {
    row.get(key)
        .ok_or_else(|| value_error(format!("Result row missing '{key}'.")))?
        .bind(py)
        .extract::<String>()
}

fn extract_required_py_f64(
    py: Python<'_>,
    row: &HashMap<String, Py<PyAny>>,
    key: &str,
) -> PyResult<f64> {
    row.get(key)
        .ok_or_else(|| value_error(format!("Result row missing '{key}'.")))?
        .bind(py)
        .extract::<f64>()
}

#[pymodule]
fn rsfgseapy(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_gsea_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_enrichment_plot_png_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_gsea_table_plot_png_py, m)?)?;
    Ok(())
}
