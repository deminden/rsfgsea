//! Redundancy penalties: turn cached redundancy scores into hit weights.

use super::cache::DecorCache;
use crate::core::{DecorOptions, DecorWeightFormula};
use anyhow::{Context, Result, bail};

#[derive(Debug, Clone)]
pub struct DecorFormulaContext {
    pub weight_formula: DecorWeightFormula,
    pub alpha: f64,
    pub gamma: f64,
    pub threshold_tau: f64,
    pub penalty_floor: f64,
    pub scale_epsilon: f64,
    pub global_median_redundancy: Option<f64>,
    pub global_q75_redundancy: Option<f64>,
    pub(super) sorted_redundancy: Vec<f64>,
}

pub(super) fn finite_cache_redundancy(cache: &DecorCache) -> Vec<f64> {
    let mut values = cache
        .pathways
        .values()
        .flat_map(|scores| scores.redundancy.iter().copied())
        .map(f64::from)
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    values.sort_by(|a, b| a.total_cmp(b));
    values
}

pub(super) fn percentile_sorted(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    if sorted.len() == 1 {
        return Some(sorted[0]);
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        Some(sorted[lo])
    } else {
        let frac = pos - lo as f64;
        Some(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
    }
}

// Keep option validation close to the formula engine so every wrapper gets the
// same numerical guardrails before ES and null generation start.
pub(super) fn validate_decor_options(options: &DecorOptions) -> Result<()> {
    if options.alpha < 0.0 || !options.alpha.is_finite() {
        bail!("decor alpha must be a finite value >= 0");
    }
    if options.gamma < 0.0 || !options.gamma.is_finite() {
        bail!("decor gamma must be a finite value >= 0");
    }
    if !(0.0..1.0).contains(&options.threshold_tau) || !options.threshold_tau.is_finite() {
        bail!("decor threshold must be a finite value >= 0 and < 1");
    }
    if !(0.0..1.0).contains(&options.penalty_floor) || !options.penalty_floor.is_finite() {
        bail!("decor penalty floor must be a finite value >= 0 and < 1");
    }
    if options.scale_epsilon <= 0.0 || !options.scale_epsilon.is_finite() {
        bail!("decor scale epsilon must be a finite value > 0");
    }
    Ok(())
}

impl DecorFormulaContext {
    pub fn from_cache(cache: &DecorCache, options: &DecorOptions) -> Result<Self> {
        validate_decor_options(options)?;
        // Formula scaling is derived from the cache once per run, not per
        // pathway, so all pathways share one transparent penalty reference.
        let sorted_redundancy = finite_cache_redundancy(cache);
        let requires_distribution = matches!(
            options.weight_formula,
            DecorWeightFormula::ScaledRational
                | DecorWeightFormula::Q75ScaledRational
                | DecorWeightFormula::ExpScaled
                | DecorWeightFormula::QuantileRational
                | DecorWeightFormula::FloorScaledRational
        );
        if requires_distribution && sorted_redundancy.is_empty() {
            bail!(
                "selected formula {} could not compute redundancy scale because the decor cache has no finite redundancy scores",
                options.weight_formula
            );
        }
        Ok(Self {
            weight_formula: options.weight_formula,
            alpha: options.alpha,
            gamma: options.gamma,
            threshold_tau: options.threshold_tau,
            penalty_floor: options.penalty_floor,
            scale_epsilon: options.scale_epsilon,
            global_median_redundancy: percentile_sorted(&sorted_redundancy, 0.5),
            global_q75_redundancy: percentile_sorted(&sorted_redundancy, 0.75),
            sorted_redundancy,
        })
    }

    pub(super) fn median_scale(&self) -> Result<f64> {
        self.global_median_redundancy.with_context(|| {
            format!(
                "selected formula {} requires finite redundancy scores in the decor cache",
                self.weight_formula
            )
        })
    }

    pub(super) fn q75_scale(&self) -> Result<f64> {
        self.global_q75_redundancy.with_context(|| {
            format!(
                "selected formula {} requires finite redundancy scores in the decor cache",
                self.weight_formula
            )
        })
    }

    pub(super) fn redundancy_quantile(&self, r: f64) -> Result<f64> {
        if self.sorted_redundancy.is_empty() {
            bail!(
                "selected formula quantile-rational requires finite redundancy scores in the decor cache"
            );
        }
        if self.sorted_redundancy.len() == 1 {
            return Ok(1.0);
        }
        let lower = self.sorted_redundancy.partition_point(|value| *value < r);
        let upper = self.sorted_redundancy.partition_point(|value| *value <= r);
        let avg_rank = (lower + upper.saturating_sub(1)) as f64 / 2.0;
        Ok((avg_rank / (self.sorted_redundancy.len() - 1) as f64).clamp(0.0, 1.0))
    }

    pub fn penalty(&self, r: f64) -> Result<f64> {
        if !r.is_finite() {
            bail!("decor redundancy score must be finite");
        }
        let penalty = match self.weight_formula {
            DecorWeightFormula::RawRational => 1.0 / (1.0 + self.alpha * r),
            DecorWeightFormula::ScaledRational => {
                let r_scaled = r / (self.median_scale()? + self.scale_epsilon);
                1.0 / (1.0 + self.alpha * r_scaled)
            }
            DecorWeightFormula::Q75ScaledRational => {
                let r_scaled = r / (self.q75_scale()? + self.scale_epsilon);
                1.0 / (1.0 + self.alpha * r_scaled)
            }
            DecorWeightFormula::ExpScaled => {
                let r_scaled = r / (self.median_scale()? + self.scale_epsilon);
                (-self.alpha * r_scaled).exp()
            }
            DecorWeightFormula::OddsRational => {
                let r = r.clamp(0.0, 1.0 - self.scale_epsilon);
                let odds = r / (1.0 - r + self.scale_epsilon);
                1.0 / (1.0 + self.alpha * odds)
            }
            DecorWeightFormula::ThresholdRational => {
                let r_star = (r - self.threshold_tau).max(0.0);
                1.0 / (1.0 + self.alpha * r_star)
            }
            DecorWeightFormula::QuantileRational => {
                let q = self.redundancy_quantile(r)?;
                1.0 / (1.0 + self.alpha * q)
            }
            DecorWeightFormula::FloorScaledRational => {
                let r_scaled = r / (self.median_scale()? + self.scale_epsilon);
                let base = 1.0 / (1.0 + self.alpha * r_scaled);
                self.penalty_floor + (1.0 - self.penalty_floor) * base
            }
            DecorWeightFormula::PowerRetention => (1.0 - r.clamp(0.0, 1.0)).powf(self.gamma),
        };
        if penalty.is_finite() && penalty >= 0.0 {
            Ok(penalty)
        } else {
            bail!(
                "selected formula {} produced an invalid penalty from redundancy {}",
                self.weight_formula,
                r
            )
        }
    }

    pub(super) fn penalties_for(&self, redundancy: &[f64]) -> Result<Vec<f64>> {
        redundancy.iter().map(|&r| self.penalty(r)).collect()
    }
}
