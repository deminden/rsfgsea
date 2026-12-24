//! SciPy/xsf-compatible regularized incomplete gamma for the Blitz CDF.
//!
//! Ported from scipy/xsf commit 33768a09623689efdf7bcaf0afa167341dda0758.

#![allow(clippy::excessive_precision)]

mod coefficients;

use coefficients::{
    GAMMA_A, GAMMA_B, GAMMA_C, IGAM_ASYMP_COEFF_D, IGAM_ASYMP_COEFF_K, IGAM_ASYMP_COEFF_N,
    IGAM_BIG, IGAM_BIGINV, IGAM_LARGE, IGAM_LARGERATIO, IGAM_MAXITER, IGAM_SMALL, IGAM_SMALLRATIO,
    LANCZOS_G, LANCZOS_SUM_EXPG_SCALED_DENOM, LANCZOS_SUM_EXPG_SCALED_NUM, LOGPI, LS2PI, M_SQRT1_2,
    M_SQRT2, MACHEP, MAXLGM, MAXLOG, NDTR_P, NDTR_Q, NDTR_R, NDTR_S, NDTR_T, NDTR_U, SCIPY_EULER,
    UNITY_EP, UNITY_EQ, UNITY_LP, UNITY_LQ, ZETA_INTS_2_TO_41,
};

pub(crate) fn scipy_gammainc(a: f64, x: f64) -> f64 {
    igam(a, x)
}

fn polevl(x: f64, coef: &[f64]) -> f64 {
    let mut ans = coef[0];
    for value in &coef[1..] {
        ans = ans * x + value;
    }
    ans
}

fn p1evl(x: f64, coef: &[f64]) -> f64 {
    let mut ans = x + coef[0];
    for value in &coef[1..] {
        ans = ans * x + value;
    }
    ans
}

fn ratevl(x: f64, num: &[f64], denom: &[f64]) -> f64 {
    let absx = x.abs();
    let y;
    let mut num_ans;
    let mut denom_ans;
    if absx > 1.0 {
        y = 1.0 / x;
        num_ans = *num.last().unwrap();
        for value in num[..num.len() - 1].iter().rev() {
            num_ans = num_ans * y + value;
        }
        denom_ans = *denom.last().unwrap();
        for value in denom[..denom.len() - 1].iter().rev() {
            denom_ans = denom_ans * y + value;
        }
        x.powi(num.len() as i32 - denom.len() as i32) * num_ans / denom_ans
    } else {
        y = x;
        num_ans = num[0];
        for value in &num[1..] {
            num_ans = num_ans * y + value;
        }
        denom_ans = denom[0];
        for value in &denom[1..] {
            denom_ans = denom_ans * y + value;
        }
        num_ans / denom_ans
    }
}

fn lanczos_sum_expg_scaled(x: f64) -> f64 {
    ratevl(
        x,
        &LANCZOS_SUM_EXPG_SCALED_NUM,
        &LANCZOS_SUM_EXPG_SCALED_DENOM,
    )
}

fn cephes_log1p(x: f64) -> f64 {
    let z = 1.0 + x;
    if !(M_SQRT1_2..=M_SQRT2).contains(&z) {
        return z.ln();
    }
    let z2 = x * x;
    x + (-0.5 * z2 + x * (z2 * polevl(x, &UNITY_LP) / p1evl(x, &UNITY_LQ)))
}

fn log1pmx(x: f64) -> f64 {
    if x.abs() < 0.5 {
        let mut xfac = x;
        let mut res = 0.0;
        for n in 2..500u64 {
            xfac *= -x;
            let term = xfac / n as f64;
            res += term;
            if term.abs() < MACHEP * res.abs() {
                break;
            }
        }
        res
    } else {
        cephes_log1p(x) - x
    }
}

fn cephes_expm1(x: f64) -> f64 {
    if !x.is_finite() {
        if x.is_nan() || x > 0.0 {
            return x;
        }
        return -1.0;
    }
    if !(-0.5..=0.5).contains(&x) {
        return x.exp() - 1.0;
    }
    let xx = x * x;
    let r = x * polevl(xx, &UNITY_EP);
    let r = r / (polevl(xx, &UNITY_EQ) - r);
    r + r
}

fn lgam1p_taylor(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let mut res = -SCIPY_EULER * x;
    let mut xfac = -x;
    for n in 2..42usize {
        xfac *= -x;
        let coeff = ZETA_INTS_2_TO_41[n - 2] * xfac / n as f64;
        res += coeff;
        if coeff.abs() < MACHEP * res.abs() {
            break;
        }
    }
    res
}

fn lgam1p(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        lgam1p_taylor(x)
    } else if (x - 1.0).abs() < 0.5 {
        x.ln() + lgam1p_taylor(x - 1.0)
    } else {
        lgam(x + 1.0)
    }
}

fn sinpi(x: f64) -> f64 {
    (std::f64::consts::PI * x).sin()
}

fn lgam_large_x(x: f64) -> f64 {
    let q = (x - 0.5) * x.ln() - x + LS2PI;
    if x > 1.0e8 {
        return q;
    }
    let p = 1.0 / (x * x);
    let p = ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p
        + 0.0833333333333333333333)
        / x;
    q + p
}

fn lgam_sgn(mut x: f64) -> (f64, i32) {
    let mut sign = 1;
    if !x.is_finite() {
        return (x, sign);
    }
    if x < -34.0 {
        let q = -x;
        let (w, _) = lgam_sgn(q);
        let mut p = q.floor();
        if p == q {
            return (f64::INFINITY, sign);
        }
        let i = p as i32;
        sign = if (i & 1) == 0 { -1 } else { 1 };
        let mut z = q - p;
        if z > 0.5 {
            p += 1.0;
            z = p - q;
        }
        z = q * sinpi(z);
        if z == 0.0 {
            return (f64::INFINITY, sign);
        }
        return (LOGPI - z.ln() - w, sign);
    }
    if x < 13.0 {
        let mut z = 1.0;
        let mut p = 0.0;
        let mut u = x;
        while u >= 3.0 {
            p -= 1.0;
            u = x + p;
            z *= u;
        }
        while u < 2.0 {
            if u == 0.0 {
                return (f64::INFINITY, sign);
            }
            z /= u;
            p += 1.0;
            u = x + p;
        }
        let z = if z < 0.0 {
            sign = -1;
            -z
        } else {
            sign = 1;
            z
        };
        if u == 2.0 {
            return (z.ln(), sign);
        }
        p -= 2.0;
        x += p;
        let p = x * polevl(x, &GAMMA_B) / p1evl(x, &GAMMA_C);
        return (z.ln() + p, sign);
    }
    if x > MAXLGM {
        return (sign as f64 * f64::INFINITY, sign);
    }
    if x >= 1000.0 {
        return (lgam_large_x(x), sign);
    }
    let q = (x - 0.5) * x.ln() - x + LS2PI;
    let p = 1.0 / (x * x);
    (q + polevl(p, &GAMMA_A) / x, sign)
}

fn lgam(x: f64) -> f64 {
    lgam_sgn(x).0
}

fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return -erf(-x);
    }
    if x.abs() > 1.0 {
        return 1.0 - erfc(x);
    }
    let z = x * x;
    x * polevl(z, &NDTR_T) / p1evl(z, &NDTR_U)
}

fn erfc(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a.abs();
    if x < 1.0 {
        return 1.0 - erf(a);
    }
    let z = -a * a;
    if z < -MAXLOG {
        return if a < 0.0 { 2.0 } else { 0.0 };
    }
    let z = z.exp();
    let (p, q) = if x < 8.0 {
        (polevl(x, &NDTR_P), p1evl(x, &NDTR_Q))
    } else {
        (polevl(x, &NDTR_R), p1evl(x, &NDTR_S))
    };
    let y = (z * p) / q;
    let y = if a < 0.0 { 2.0 - y } else { y };
    if y != 0.0 {
        y
    } else if a < 0.0 {
        2.0
    } else {
        0.0
    }
}

fn igam_fac(a: f64, x: f64) -> f64 {
    if (a - x).abs() > 0.4 * a.abs() {
        let ax = a * x.ln() - x - lgam(a);
        if ax < -MAXLOG {
            return 0.0;
        }
        return ax.exp();
    }
    let fac = a + LANCZOS_G - 0.5;
    let mut res = (fac / 1.0f64.exp()).sqrt() / lanczos_sum_expg_scaled(a);
    if a < 200.0 && x < 200.0 {
        res *= (a - x).exp() * (x / fac).powf(a);
    } else {
        let num = x - a - LANCZOS_G + 0.5;
        res *= (a * log1pmx(num / fac) + x * (0.5 - LANCZOS_G) / fac).exp();
    }
    res
}

fn igamc_continued_fraction(a: f64, x: f64) -> f64 {
    let ax = igam_fac(a, x);
    if ax == 0.0 {
        return 0.0;
    }
    let mut y = 1.0 - a;
    let mut z = x + y + 1.0;
    let mut c = 0.0;
    let mut pkm2 = 1.0;
    let mut qkm2 = x;
    let mut pkm1 = x + 1.0;
    let mut qkm1 = z * x;
    let mut ans = pkm1 / qkm1;
    for _ in 0..IGAM_MAXITER {
        c += 1.0;
        y += 1.0;
        z += 2.0;
        let yc = y * c;
        let pk = pkm1 * z - pkm2 * yc;
        let qk = qkm1 * z - qkm2 * yc;
        let t = if qk != 0.0 {
            let r = pk / qk;
            let t = ((ans - r) / r).abs();
            ans = r;
            t
        } else {
            1.0
        };
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if pk.abs() > IGAM_BIG {
            pkm2 *= IGAM_BIGINV;
            pkm1 *= IGAM_BIGINV;
            qkm2 *= IGAM_BIGINV;
            qkm1 *= IGAM_BIGINV;
        }
        if t <= MACHEP {
            break;
        }
    }
    ans * ax
}

fn igam_series(a: f64, x: f64) -> f64 {
    let ax = igam_fac(a, x);
    if ax == 0.0 {
        return 0.0;
    }
    let mut r = a;
    let mut c = 1.0;
    let mut ans = 1.0;
    for _ in 0..IGAM_MAXITER {
        r += 1.0;
        c *= x / r;
        ans += c;
        if c <= MACHEP * ans {
            break;
        }
    }
    ans * ax / a
}

fn igamc_series(a: f64, x: f64) -> f64 {
    let mut fac = 1.0;
    let mut sum = 0.0;
    for n in 1..IGAM_MAXITER {
        fac *= -x / n as f64;
        let term = fac / (a + n as f64);
        sum += term;
        if term.abs() <= MACHEP * sum.abs() {
            break;
        }
    }
    let logx = x.ln();
    let term = -cephes_expm1(a * logx - lgam1p(a));
    term - (a * logx - lgam(a)).exp() * sum
}

#[derive(Clone, Copy)]
enum IgamKind {
    Igam,
    Igamc,
}

fn asymptotic_series(a: f64, x: f64, func: IgamKind) -> f64 {
    let lambda = x / a;
    let sigma = (x - a) / a;
    let sgn = match func {
        IgamKind::Igam => -1.0,
        IgamKind::Igamc => 1.0,
    };
    let eta = if lambda > 1.0 {
        (-2.0 * log1pmx(sigma)).sqrt()
    } else if lambda < 1.0 {
        -(-2.0 * log1pmx(sigma)).sqrt()
    } else {
        0.0
    };
    let mut res = 0.5 * erfc(sgn * eta * (a / 2.0).sqrt());
    let mut etapow = [0.0f64; IGAM_ASYMP_COEFF_N];
    etapow[0] = 1.0;
    let mut maxpow = 0usize;
    let mut sum: f64 = 0.0;
    let mut afac = 1.0;
    let mut absoldterm = f64::INFINITY;
    for coeffs in IGAM_ASYMP_COEFF_D.iter().take(IGAM_ASYMP_COEFF_K) {
        let mut ck = coeffs[0];
        for n in 1..IGAM_ASYMP_COEFF_N {
            if n > maxpow {
                etapow[n] = eta * etapow[n - 1];
                maxpow += 1;
            }
            let ckterm = coeffs[n] * etapow[n];
            ck += ckterm;
            if ckterm.abs() < MACHEP * ck.abs() {
                break;
            }
        }
        let term = ck * afac;
        let absterm = term.abs();
        if absterm > absoldterm {
            break;
        }
        sum += term;
        if absterm < MACHEP * sum.abs() {
            break;
        }
        absoldterm = absterm;
        afac /= a;
    }
    res += sgn * (-0.5 * a * eta * eta).exp() * sum / (2.0 * std::f64::consts::PI * a).sqrt();
    res
}

fn igam(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 || a < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 1.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 0.0;
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0.0 };
    }
    if x.is_infinite() {
        return 1.0;
    }
    let absxma_a = (x - a).abs() / a;
    if (a > IGAM_SMALL && a < IGAM_LARGE && absxma_a < IGAM_SMALLRATIO)
        || (a > IGAM_LARGE && absxma_a < IGAM_LARGERATIO / a.sqrt())
    {
        return asymptotic_series(a, x, IgamKind::Igam);
    }
    if x > 1.0 && x > a {
        return 1.0 - igamc(a, x);
    }
    igam_series(a, x)
}

fn igamc(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 || a < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 1.0;
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 1.0 };
    }
    if x.is_infinite() {
        return 0.0;
    }
    let absxma_a = (x - a).abs() / a;
    if (a > IGAM_SMALL && a < IGAM_LARGE && absxma_a < IGAM_SMALLRATIO)
        || (a > IGAM_LARGE && absxma_a < IGAM_LARGERATIO / a.sqrt())
    {
        return asymptotic_series(a, x, IgamKind::Igamc);
    }
    if x > 1.1 {
        if x < a {
            1.0 - igam_series(a, x)
        } else {
            igamc_continued_fraction(a, x)
        }
    } else if x <= 0.5 {
        if -0.4 / x.ln() < a {
            1.0 - igam_series(a, x)
        } else {
            igamc_series(a, x)
        }
    } else if x * 1.1 < a {
        1.0 - igam_series(a, x)
    } else {
        igamc_series(a, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    struct GammaTraceRow {
        pathway: String,
        branch: String,
        es_or_minus_es: f64,
        alpha: f64,
        beta: f64,
        z: f64,
        raw_gamma_prob: f64,
        fallback_used: bool,
        gamma_prob: f64,
        pval: f64,
        nes: f64,
        fdr: f64,
    }

    fn assert_bits(label: &str, observed: f64, expected: f64) {
        assert_eq!(
            observed.to_bits(),
            expected.to_bits(),
            "{label}: observed {observed}, expected {expected}"
        );
    }

    #[test]
    fn scipy_gammainc_branch_cases_match_conda_reference() {
        let cases = [
            ("zero", 2.5, 0.0, 0.0),
            ("continued_fraction", 2.5, 5.0, 0.9247647538534878),
            ("series", 12.0, 7.5, 0.07924130947478916),
            ("small_x_series", 0.5, 0.4, 0.6289066304773024),
            ("asymptotic_small", 30.0, 31.0, 0.5953478209656109),
            ("asymptotic_large", 250.0, 255.0, 0.6312601781833672),
        ];
        for (label, a, x, expected) in cases {
            assert_bits(label, scipy_gammainc(a, x), expected);
        }
        assert!(scipy_gammainc(f64::NAN, 1.0).is_nan());
        assert!(scipy_gammainc(1.0, f64::NAN).is_nan());
        assert!(scipy_gammainc(f64::INFINITY, f64::INFINITY).is_nan());
        assert_eq!(scipy_gammainc(f64::INFINITY, 5.0), 0.0);
        assert_eq!(scipy_gammainc(5.0, f64::INFINITY), 1.0);
    }

    #[test]
    fn scipy_gammaincc_internal_branches_match_conda_reference() {
        let cases = [
            ("cf", 2.5, 5.0, 0.07523524614651217),
            ("one_minus_series", 12.0, 7.5, 0.9207586905252109),
            ("small_x_igamc_series", 0.1, 0.2, 0.12058037320994318),
            ("mid_x_igamc_series", 0.1, 0.8, 0.03360534614327161),
            ("asymptotic", 30.0, 31.0, 0.40465217903438916),
        ];
        for (label, a, x, expected) in cases {
            assert_bits(label, igamc(a, x), expected);
        }
    }

    #[test]
    fn scipy_gammainc_matches_blitz_gamma_traces() {
        let root = env!("CARGO_MANIFEST_DIR");
        for prefix in ["synthetic", "edgecases", "publication_fgsea"] {
            let path = format!("{root}/tests/data/blitz_reference/{prefix}.trace_gamma.tsv");
            let mut reader = csv::ReaderBuilder::new()
                .delimiter(b'\t')
                .from_path(&path)
                .unwrap_or_else(|err| panic!("failed to open {path}: {err}"));
            for row in reader.deserialize::<GammaTraceRow>() {
                let row = row.unwrap();
                let observed = scipy_gammainc(row.alpha, row.z);
                assert_bits(
                    &format!("{prefix} {} raw_gamma_prob", row.pathway),
                    observed,
                    row.raw_gamma_prob,
                );
                if !row.fallback_used {
                    assert_bits(
                        &format!("{prefix} {} gamma_prob", row.pathway),
                        observed,
                        row.gamma_prob,
                    );
                }
                assert!(row.es_or_minus_es.is_finite());
                assert!(row.beta.is_finite());
                assert!(row.pval.is_finite());
                assert!(row.nes.is_finite());
                assert!(row.fdr.is_finite());
                assert!(row.branch == "pos" || row.branch == "neg");
            }
        }
    }
}
