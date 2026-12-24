//! Tick placement and number formatting.

pub(super) const OPPOSITE_SIGN_AXIS_CLIP_RATIO: f64 = 0.05;

pub(super) fn format_scientific_value(value: f64) -> String {
    if !value.is_finite() {
        return "NA".to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }

    let exponent = value.abs().log10().floor() as i32;
    let mantissa = value / 10f64.powi(exponent);
    let mut formatted = format!("{:.1}e{:+03}", mantissa, exponent);
    formatted = formatted.replace("e+0", "e");
    formatted = formatted.replace("e-0", "e-");
    formatted = formatted.replace("e+", "e");
    formatted
}

pub(super) fn compute_y_axis(
    data_min: f64,
    data_max: f64,
    target_ticks: usize,
) -> (f64, f64, f64, Vec<f64>) {
    if data_min >= 0.0
        || (data_max > 0.0
            && data_min < 0.0
            && (-data_min / data_max) <= OPPOSITE_SIGN_AXIS_CLIP_RATIO)
    {
        let range = nice_number(data_max.max(1e-12), false);
        let step = nice_number(range / (target_ticks.saturating_sub(1).max(1) as f64), true);
        let axis_min = 0.0;
        let axis_max = (data_max / step).ceil() * step;

        let mut ticks = Vec::new();
        let mut value = axis_min;
        while value <= axis_max + step * 0.5 {
            ticks.push(if value.abs() < step * 1e-6 {
                0.0
            } else {
                value
            });
            value += step;
        }

        return (axis_min, axis_max, step, ticks);
    }

    if data_max <= 0.0
        || (data_min < 0.0
            && data_max > 0.0
            && (data_max / -data_min) <= OPPOSITE_SIGN_AXIS_CLIP_RATIO)
    {
        let range = nice_number((-data_min).max(1e-12), false);
        let step = nice_number(range / (target_ticks.saturating_sub(1).max(1) as f64), true);
        let axis_min = (data_min / step).floor() * step;
        let axis_max = 0.0;

        let mut ticks = Vec::new();
        let mut value = axis_min;
        while value <= axis_max + step * 0.5 {
            ticks.push(if value.abs() < step * 1e-6 {
                0.0
            } else {
                value
            });
            value += step;
        }

        return (axis_min, axis_max, step, ticks);
    }

    let range = nice_number(data_max - data_min, false);
    let step = nice_number(range / (target_ticks.saturating_sub(1).max(1) as f64), true);
    let axis_min = (data_min / step).floor() * step;
    let axis_max = (data_max / step).ceil() * step;

    let mut ticks = Vec::new();
    let mut value = axis_min;
    while value <= axis_max + step * 0.5 {
        let rounded = if value.abs() < step * 1e-6 {
            0.0
        } else {
            value
        };
        ticks.push(rounded);
        value += step;
    }

    (axis_min, axis_max, step, ticks)
}

pub(super) fn nice_number(value: f64, round: bool) -> f64 {
    let exponent = value.abs().log10().floor();
    let fraction = value / 10f64.powf(exponent);

    let nice_fraction = if round {
        if fraction < 1.5 {
            1.0
        } else if fraction < 3.0 {
            2.0
        } else if fraction < 7.0 {
            5.0
        } else {
            10.0
        }
    } else if fraction <= 1.0 {
        1.0
    } else if fraction <= 2.0 {
        2.0
    } else if fraction <= 5.0 {
        5.0
    } else {
        10.0
    };

    nice_fraction * 10f64.powf(exponent)
}

pub(super) fn format_axis_tick(value: f64, step: f64) -> String {
    let decimals = if step >= 1.0 {
        0usize
    } else {
        (-step.abs().log10()).ceil().max(0.0) as usize
    };

    let value = if value.abs() < step.abs() * 1e-6 {
        0.0
    } else {
        value
    };

    format!("{value:.decimals$}")
}
