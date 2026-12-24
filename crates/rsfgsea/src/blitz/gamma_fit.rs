//! Gamma maximum-likelihood fit matching `scipy.stats.gamma.fit(floc=0)`.

use super::compat::{numpy_log_f32, numpy_pairwise_sum_f32};
use super::tail::scipy_polevl;
use anyhow::{Result, bail};

#[derive(Debug, Clone)]
pub(super) struct GammaFit {
    pub(super) alpha: f64,
    pub(super) beta: f64,
}

pub(super) struct GammaFitScratch {
    pub(super) clean: Vec<f64>,
    pub(super) clean_f32: Vec<f32>,
    pub(super) log_f32: Vec<f32>,
}

impl GammaFitScratch {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            clean: Vec::with_capacity(capacity),
            clean_f32: Vec::with_capacity(capacity),
            log_f32: Vec::with_capacity(capacity),
        }
    }
}

pub(super) fn fit_gamma_floc0_with_scratch(
    values: &[f64],
    scratch: &mut GammaFitScratch,
) -> Result<GammaFit> {
    scratch.clean.clear();
    scratch
        .clean
        .extend(values.iter().copied().filter(|v| v.is_finite() && *v > 0.0));
    if scratch.clean.is_empty() {
        bail!("cannot fit gamma distribution to an empty positive sample.");
    }
    scratch.clean_f32.clear();
    scratch
        .clean_f32
        .extend(scratch.clean.iter().map(|v| *v as f32));
    scratch.log_f32.clear();
    scratch
        .log_f32
        .extend(scratch.clean_f32.iter().map(|v| numpy_log_f32(*v)));
    let n = scratch.clean_f32.len() as f32;
    let mean = numpy_pairwise_sum_f32(&scratch.clean_f32) / n;
    let mean_log = numpy_pairwise_sum_f32(&scratch.log_f32) / n;
    let s = numpy_log_f32(mean) - mean_log;
    let estimate = (3.0_f32 - s + ((s - 3.0).powi(2) + 24.0 * s).sqrt()) / (12.0 * s);
    let alpha =
        solve_gamma_shape_brentq((estimate * 0.6) as f64, (estimate * 1.4) as f64, s as f64);
    Ok(GammaFit {
        alpha,
        beta: (mean / alpha as f32) as f64,
    })
}

pub(super) fn solve_gamma_shape_brentq(lo: f64, hi: f64, s: f64) -> f64 {
    let f = |a: f64| a.ln() - scipy_digamma(a) - s;
    let mut fpre = f(lo);
    let mut fcur = f(hi);
    if fpre == 0.0 {
        return lo;
    }
    if fcur == 0.0 {
        return hi;
    }
    if !fpre.is_finite() || !fcur.is_finite() || fpre.is_sign_negative() == fcur.is_sign_negative()
    {
        return (lo + hi) * 0.5;
    }

    let mut xpre = lo;
    let mut xcur = hi;
    let mut xblk = 0.0;
    let mut fblk = 0.0;
    let mut spre = 0.0;
    let mut scur = 0.0;
    const XTOL: f64 = 2e-12;
    const RTOL: f64 = 8.881_784_197_001_252e-16;

    for _ in 0..100 {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }

        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;

            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }

        let delta = (XTOL + RTOL * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return xcur;
        }

        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }

        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
    }
    xcur
}

pub(super) fn scipy_digamma(x: f64) -> f64 {
    const NEG_ROOT: f64 = -0.504_083_008_264_455_4;
    const NEG_ROOT_VAL: f64 = 7.289_763_902_976_895e-17;

    if (x - NEG_ROOT).abs() < 0.3 {
        return scipy_digamma_zeta_series(x, NEG_ROOT, NEG_ROOT_VAL);
    }
    scipy_cephes_psi(x)
}

pub(super) fn scipy_digamma_zeta_series(mut z: f64, root: f64, root_val: f64) -> f64 {
    let mut res = root_val;
    let mut coeff = -1.0;
    z -= root;
    for n in 1..100 {
        coeff *= -z;
        let term = coeff * scipy_hurwitz_zeta(n + 1, root);
        res += term;
        if term.abs() < f64::EPSILON * res.abs() {
            break;
        }
    }
    res
}

pub(super) fn scipy_hurwitz_zeta(n: i32, q: f64) -> f64 {
    // Only used for the negative-root digamma series; blitz gamma fits stay positive.
    (0..200_000)
        .map(|k| (q + k as f64).powi(-n))
        .take_while(|term| term.is_finite() && term.abs() > f64::EPSILON)
        .sum()
}

pub(super) fn scipy_cephes_psi(mut x: f64) -> f64 {
    const EULER: f64 = std::f64::consts::EULER_GAMMA;
    let mut y = 0.0;

    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY.copysign(-x);
    }
    if x < 0.0 {
        let r = x.fract();
        if r == 0.0 {
            return f64::NAN;
        }
        y = -std::f64::consts::PI / (std::f64::consts::PI * r).tan();
        x = 1.0 - x;
    }

    if x <= 10.0 && x == x.floor() {
        let n = x as i32;
        for i in 1..n {
            y += 1.0 / i as f64;
        }
        return y - EULER;
    }

    if x < 1.0 {
        y -= 1.0 / x;
        x += 1.0;
    } else if x < 10.0 {
        while x > 2.0 {
            x -= 1.0;
            y += 1.0 / x;
        }
    }
    if (1.0..=2.0).contains(&x) {
        return y + scipy_digamma_imp_1_2(x);
    }
    y + scipy_psi_asy(x)
}

#[allow(clippy::excessive_precision)]
pub(super) fn scipy_digamma_imp_1_2(x: f64) -> f64 {
    const Y: f64 = 0.995_581_626_892_089_8;
    const ROOT1: f64 = 1_569_415_565.0 / 1_073_741_824.0;
    const ROOT2: f64 = (381_566_830.0 / 1_073_741_824.0) / 1_073_741_824.0;
    const ROOT3: f64 = 0.901_631_209_325_869_6e-19;
    const P: [f64; 6] = [
        -0.0020713321167745952,
        -0.045251321448739056,
        -0.28919126444774784,
        -0.65031853770896507,
        -0.32555031186804491,
        0.25479851061131551,
    ];
    const Q: [f64; 7] = [
        -0.55789841321675513e-6,
        0.0021284987017821144,
        0.054151797245674225,
        0.43593529692665969,
        1.4606242909763515,
        2.0767117023730469,
        1.0,
    ];
    let mut g = x - ROOT1;
    g -= ROOT2;
    g -= ROOT3;
    let r = scipy_polevl(x - 1.0, &P) / scipy_polevl(x - 1.0, &Q);
    g * Y + g * r
}

#[allow(clippy::excessive_precision)]
pub(super) fn scipy_psi_asy(x: f64) -> f64 {
    const A: [f64; 7] = [
        8.33333333333333333333E-2,
        -2.10927960927960927961E-2,
        7.57575757575757575758E-3,
        -4.16666666666666666667E-3,
        3.96825396825396825397E-3,
        -8.33333333333333333333E-3,
        8.33333333333333333333E-2,
    ];
    let y = if x < 1.0e17 {
        let z = 1.0 / (x * x);
        z * scipy_polevl(z, &A)
    } else {
        0.0
    };
    x.ln() - 0.5 / x - y
}
