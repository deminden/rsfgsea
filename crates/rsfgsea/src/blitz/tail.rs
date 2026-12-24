//! Tail probabilities and the inverse normal.

use super::{gamma, mpmath};
use anyhow::Result;

pub(super) fn scipy_polevl(x: f64, coef: &[f64]) -> f64 {
    let mut ans = coef[0];
    for coeff in &coef[1..] {
        ans = ans * x + coeff;
    }
    ans
}

pub(super) fn scipy_p1evl(x: f64, coef: &[f64]) -> f64 {
    let mut ans = x + coef[0];
    for coeff in &coef[1..] {
        ans = ans * x + coeff;
    }
    ans
}

#[allow(clippy::excessive_precision)]
pub(super) fn scipy_cephes_sqrtpi() -> f64 {
    2.50662827463100050242E0
}

pub(super) fn gamma_cdf(x: f64, alpha: f64, beta: f64) -> f64 {
    if !x.is_finite() || !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
        return f64::NAN;
    }
    gamma::scipy_gammainc(alpha, x / beta)
}

#[allow(clippy::manual_range_contains)]
#[cfg(test)]
pub(super) fn gamma_cdf_blitz(x: f64, alpha: f64, beta: f64, deep_accuracy: usize) -> Result<f64> {
    let prob = gamma_cdf(x, alpha, beta);
    if prob > 0.999_999_999 || prob < 0.000_000_000_01 {
        return Ok(mpmath::gammacdf(x, alpha, beta, deep_accuracy)?.cdf);
    }
    Ok(prob)
}

#[allow(clippy::manual_range_contains)]
pub(super) fn gamma_tail_probability_with_fallback_flag(
    branch: mpmath::TailBranch,
    x: f64,
    alpha: f64,
    beta: f64,
    pos_ratio: f64,
    deep_accuracy: usize,
) -> Result<(mpmath::TailProbability, bool)> {
    let prob = gamma_cdf(x, alpha, beta);
    if prob > 0.999_999_999 || prob < 0.000_000_000_01 {
        return mpmath::tail_probability(branch, x, alpha, beta, pos_ratio, deep_accuracy)
            .map(|tail| (tail, true));
    }
    let (prob_two_tailed, p_value) = match branch {
        mpmath::TailBranch::Positive => {
            let combined = (prob * pos_ratio + 1.0 - pos_ratio).min(1.0);
            let prob_two_tailed = (1.0 - combined).min(0.5);
            (prob_two_tailed, (2.0 * prob_two_tailed).min(1.0))
        }
        mpmath::TailBranch::Negative => {
            let combined = (prob - (prob * pos_ratio) + pos_ratio).min(1.0);
            let mut prob_two_tailed = (1.0 - combined).min(0.5);
            if prob_two_tailed == 0.5 {
                prob_two_tailed -= prob;
            }
            (prob_two_tailed, (2.0 * prob_two_tailed).min(1.0))
        }
    };
    Ok((
        mpmath::TailProbability {
            gamma_prob: prob,
            survival_prob: 1.0 - prob,
            prob_two_tailed,
            p_value,
        },
        false,
    ))
}

pub(super) fn normal_isf(p: f64) -> f64 {
    -scipy_ndtri(p)
}

#[allow(clippy::excessive_precision)]
pub(super) fn scipy_ndtri(y0: f64) -> f64 {
    const EXP_NEG_TWO: f64 = 0.13533528323661269189;
    const P0: [f64; 5] = [
        -5.99633501014107895267E1,
        9.80010754185999661536E1,
        -5.66762857469070293439E1,
        1.39312609387279679503E1,
        -1.23916583867381258016E0,
    ];
    const Q0: [f64; 8] = [
        1.95448858338141759834E0,
        4.67627912898881538453E0,
        8.63602421390890590575E1,
        -2.25462687854119370527E2,
        2.00260212380060660359E2,
        -8.20372256168333339912E1,
        1.59056225126211695515E1,
        -1.18331621121330003142E0,
    ];
    const P1: [f64; 9] = [
        4.05544892305962419923E0,
        3.15251094599893866154E1,
        5.71628192246421288162E1,
        4.40805073893200834700E1,
        1.46849561928858024014E1,
        2.18663306850790267539E0,
        -1.40256079171354495875E-1,
        -3.50424626827848203418E-2,
        -8.57456785154685413611E-4,
    ];
    const Q1: [f64; 8] = [
        1.57799883256466749731E1,
        4.53907635128879210584E1,
        4.13172038254672030440E1,
        1.50425385692907503408E1,
        2.50464946208309415979E0,
        -1.42182922854787788574E-1,
        -3.80806407691578277194E-2,
        -9.33259480895457427372E-4,
    ];
    const P2: [f64; 9] = [
        3.23774891776946035970E0,
        6.91522889068984211695E0,
        3.93881025292474443415E0,
        1.33303460815807542389E0,
        2.01485389549179081538E-1,
        1.23716634817820021358E-2,
        3.01581553508235416007E-4,
        2.65806974686737550832E-6,
        6.23974539184983293730E-9,
    ];
    const Q2: [f64; 8] = [
        6.02427039364742014255E0,
        3.67983563856160859403E0,
        1.37702099489081330271E0,
        2.16236993594496635890E-1,
        1.34204006088543189037E-2,
        3.28014464682127739104E-4,
        2.89247864745380683936E-6,
        6.79019408009981274425E-9,
    ];

    if y0 == 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 == 1.0 {
        return f64::INFINITY;
    }
    if !(0.0..=1.0).contains(&y0) {
        return f64::NAN;
    }

    let mut code = 1;
    let mut y = y0;
    if y > 1.0 - EXP_NEG_TWO {
        y = 1.0 - y;
        code = 0;
    }

    if y > EXP_NEG_TWO {
        y -= 0.5;
        let y2 = y * y;
        let x = y + y * (y2 * scipy_polevl(y2, &P0) / scipy_p1evl(y2, &Q0));
        return x * scipy_cephes_sqrtpi();
    }

    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * scipy_polevl(z, &P1) / scipy_p1evl(z, &Q1)
    } else {
        z * scipy_polevl(z, &P2) / scipy_p1evl(z, &Q2)
    };
    let x = x0 - x1;
    if code != 0 { -x } else { x }
}
