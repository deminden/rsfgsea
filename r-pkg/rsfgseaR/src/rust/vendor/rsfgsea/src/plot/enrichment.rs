//! The single-pathway enrichment plot.

use super::EnrichmentPlotOptions;
use super::axis::{compute_y_axis, format_axis_tick};
use super::data::build_enrichment_plot_data;
use super::draw::{
    BLACK, DARK_GRAY, GREEN, LIGHT_GRAY, RED, TRANSPARENT, WHITE, draw_dotted_horizontal_line,
    draw_text, draw_text_centered, draw_thick_line_segment, draw_vertical_text_centered,
    grid_color_for_dpi, inches_to_pixels, load_plot_font, save_png_with_dpi, scaled_px_i32,
};
use crate::core::{Pathway, RankedList, ScoreType};
use anyhow::{Result, bail};
use image::RgbaImage;
use imageproc::drawing::{draw_filled_rect_mut, draw_line_segment_mut, text_size};
use imageproc::rect::Rect;
use std::path::Path;

pub fn write_enrichment_plot_png<P: AsRef<Path>>(
    ranks: &RankedList,
    pathway: &Pathway,
    output_path: P,
    score_type: ScoreType,
    gsea_param: f64,
    options: &EnrichmentPlotOptions,
) -> Result<()> {
    if !options.width_inches.is_finite()
        || !options.height_inches.is_finite()
        || options.width_inches <= 0.0
        || options.height_inches <= 0.0
        || options.dpi == 0
    {
        bail!("plot size in inches and dpi must be finite positive values");
    }

    let pixel_width = inches_to_pixels(options.width_inches, options.dpi);
    let pixel_height = inches_to_pixels(options.height_inches, options.dpi);
    if pixel_width < 320 || pixel_height < 240 {
        bail!("plot dimensions must be at least 320x240 pixels");
    }
    let dpi_scale = options.dpi as f32 / 300.0;

    let plot = build_enrichment_plot_data(ranks, pathway, score_type, gsea_param)?;
    let x_end = ranks.len().max(1);

    let mut data_y_min = plot
        .running_score
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::INFINITY, f64::min)
        .min(0.0)
        .min(plot.es);
    let mut data_y_max = plot
        .running_score
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(0.0)
        .max(plot.es);
    if !data_y_min.is_finite() || !data_y_max.is_finite() {
        bail!("failed to compute finite plot bounds");
    }
    if (data_y_max - data_y_min).abs() < 1e-12 {
        data_y_min -= 0.1;
        data_y_max += 0.1;
    }
    let (y_min, y_max, y_step, y_ticks) = compute_y_axis(data_y_min, data_y_max, 6);

    let background = if options.transparent_background {
        TRANSPARENT
    } else {
        WHITE
    };
    let mut img = RgbaImage::from_pixel(pixel_width, pixel_height, background);

    let left_margin = scaled_px_i32(122.0, dpi_scale);
    let right_margin = scaled_px_i32(20.0, dpi_scale);
    let top_margin = scaled_px_i32(90.0, dpi_scale);
    let bottom_margin = scaled_px_i32(80.0, dpi_scale);
    let plot_left = left_margin;
    let plot_top = top_margin;
    let plot_width = pixel_width as i32 - left_margin - right_margin;
    let plot_height = pixel_height as i32 - top_margin - bottom_margin;
    if plot_width <= 0 || plot_height <= 0 {
        bail!("plot dimensions leave no drawable area");
    }
    let plot_rect = Rect::at(plot_left, plot_top).of_size(plot_width as u32, plot_height as u32);

    draw_filled_rect_mut(&mut img, plot_rect, background);
    draw_line_segment_mut(
        &mut img,
        (plot_left as f32, plot_top as f32),
        (plot_left as f32, (plot_top + plot_height) as f32),
        BLACK,
    );
    draw_line_segment_mut(
        &mut img,
        (plot_left as f32, (plot_top + plot_height) as f32),
        (
            (plot_left + plot_width) as f32,
            (plot_top + plot_height) as f32,
        ),
        BLACK,
    );
    draw_line_segment_mut(
        &mut img,
        (plot_left as f32, plot_top as f32),
        ((plot_left + plot_width) as f32, plot_top as f32),
        LIGHT_GRAY,
    );
    draw_line_segment_mut(
        &mut img,
        ((plot_left + plot_width) as f32, plot_top as f32),
        (
            (plot_left + plot_width) as f32,
            (plot_top + plot_height) as f32,
        ),
        LIGHT_GRAY,
    );

    let map_x =
        |x: usize| -> f32 { plot_left as f32 + (x as f32 / x_end as f32) * plot_width as f32 };
    let map_y = |y: f64| -> f32 {
        plot_top as f32 + ((y_max - y) / (y_max - y_min)) as f32 * plot_height as f32
    };

    let font = load_plot_font().map_err(|err| anyhow::anyhow!(err.clone()))?;
    let tick_scale = 26.0f32 * dpi_scale;
    let title_scale = 28.0f32 * dpi_scale;
    let axis_label_scale = 28.0f32 * dpi_scale;
    let grid_color = grid_color_for_dpi(options.dpi);
    let x_ticks = [0usize, x_end / 4, x_end / 2, (x_end * 3) / 4, x_end];
    let y_tick_labels: Vec<String> = y_ticks
        .iter()
        .map(|value| format_axis_tick(*value, y_step))
        .collect();
    let max_y_tick_label_width = y_tick_labels
        .iter()
        .map(|label| text_size(tick_scale, &font, label).0 as i32)
        .max()
        .unwrap_or(0);

    for value in x_ticks {
        let x = map_x(value);
        draw_thick_line_segment(
            &mut img,
            (x, plot_top as f32),
            (x, (plot_top + plot_height) as f32),
            scaled_px_i32(0.0, dpi_scale),
            grid_color,
        );
    }
    for &value in &y_ticks {
        if value.abs() < 1e-12 {
            continue;
        }
        let y = map_y(value);
        draw_thick_line_segment(
            &mut img,
            (plot_left as f32, y),
            ((plot_left + plot_width) as f32, y),
            scaled_px_i32(0.0, dpi_scale),
            grid_color,
        );
    }

    let zero_y = map_y(0.0);
    draw_line_segment_mut(
        &mut img,
        (plot_left as f32, zero_y),
        ((plot_left + plot_width) as f32, zero_y),
        BLACK,
    );
    let es_y = map_y(plot.es);
    draw_dotted_horizontal_line(
        &mut img,
        plot_left as f32,
        (plot_left + plot_width) as f32,
        es_y,
        scaled_px_i32(1.0, dpi_scale),
        12.0 * dpi_scale,
        8.0 * dpi_scale,
        RED,
    );

    for &[(x0, y0), (x1, y1)] in plot.running_score.array_windows::<2>() {
        draw_thick_line_segment(
            &mut img,
            (map_x(x0), map_y(y0)),
            (map_x(x1), map_y(y1)),
            scaled_px_i32(1.0, dpi_scale),
            GREEN,
        );
    }

    let rug_center = (plot_top + plot_height) as f32;
    let rug_bottom = rug_center + 18.0 * dpi_scale;
    let rug_top = rug_center - 24.0 * dpi_scale;
    let rug_width = scaled_px_i32(2.0, dpi_scale).max(1);
    for &hit in &plot.hit_positions {
        let x = map_x(hit);
        let rect = Rect::at(x.round() as i32 - rug_width / 2, rug_top.round() as i32).of_size(
            rug_width as u32,
            (rug_bottom - rug_top).round().max(1.0) as u32,
        );
        draw_filled_rect_mut(&mut img, rect, DARK_GRAY);
    }

    for (value, label) in y_ticks.iter().zip(y_tick_labels.iter()) {
        let y = map_y(*value);
        draw_line_segment_mut(
            &mut img,
            ((plot_left - scaled_px_i32(7.0, dpi_scale)) as f32, y),
            (plot_left as f32, y),
            BLACK,
        );
        let (label_width, _) = text_size(tick_scale, &font, label);
        draw_text(
            &mut img,
            font,
            plot_left - scaled_px_i32(12.0, dpi_scale) - label_width as i32,
            y.round() as i32 - scaled_px_i32(12.0, dpi_scale),
            tick_scale,
            label,
            BLACK,
        );
    }

    let tick_top = plot_top + plot_height + scaled_px_i32(22.0, dpi_scale);
    let tick_bottom = tick_top + scaled_px_i32(7.0, dpi_scale);
    let tick_label_y = tick_bottom + scaled_px_i32(8.0, dpi_scale);
    for value in x_ticks {
        let x = map_x(value);
        draw_line_segment_mut(
            &mut img,
            (x, tick_top as f32),
            (x, tick_bottom as f32),
            BLACK,
        );
        let label = value.to_string();
        let (label_width, _) = text_size(tick_scale, &font, &label);
        let label_x = if value == 0 {
            plot_left
        } else if value == x_end {
            plot_left + plot_width - label_width as i32
        } else {
            x.round() as i32 - (label_width as i32 / 2)
        };
        draw_text(
            &mut img,
            font,
            label_x,
            tick_label_y,
            tick_scale,
            &label,
            BLACK,
        );
    }

    if let Some(title) = options.title.as_deref() {
        draw_text_centered(
            &mut img,
            font,
            pixel_width as i32 / 2,
            scaled_px_i32(24.0, dpi_scale),
            title_scale,
            title,
            BLACK,
        );
    }
    draw_text_centered(
        &mut img,
        font,
        pixel_width as i32 / 2,
        pixel_height as i32 - scaled_px_i32(28.0, dpi_scale),
        axis_label_scale,
        "rank",
        BLACK,
    );
    draw_vertical_text_centered(
        &mut img,
        font,
        plot_left - scaled_px_i32(30.0, dpi_scale) - max_y_tick_label_width,
        plot_top + plot_height / 2,
        axis_label_scale,
        "enrichment score",
        BLACK,
    );

    save_png_with_dpi(&img, output_path, options.dpi)?;
    Ok(())
}
