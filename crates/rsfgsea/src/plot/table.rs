//! The multi-pathway GSEA table.

use super::GseaTablePlotOptions;
use super::axis::format_scientific_value;
use super::data::build_gsea_table_plot_data;
use super::draw::{
    BLACK, DARK_GRAY, TRANSPARENT, WHITE, draw_text_centered, draw_text_right_aligned,
    draw_thick_line_segment, inches_to_pixels, load_plot_font, save_png_with_dpi, scaled_px_i32,
};
use crate::core::{EnrichmentResult, Pathway, RankedList};
use anyhow::{Result, bail};
use image::imageops::{FilterType, resize};
use image::{Rgba, RgbaImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_line_segment_mut, text_size};
use imageproc::rect::Rect;
use std::path::Path;

pub fn write_gsea_table_plot_png<P: AsRef<Path>>(
    ranks: &RankedList,
    pathways: &[Pathway],
    results: &[EnrichmentResult],
    output_path: P,
    gsea_param: f64,
    options: &GseaTablePlotOptions,
) -> Result<()> {
    const TABLE_RENDER_SUPERSAMPLE: u32 = 2;

    if !options.width_inches.is_finite()
        || options.width_inches <= 0.0
        || options.dpi == 0
        || matches!(options.height_inches, Some(h) if !h.is_finite() || h <= 0.0)
    {
        bail!("plot size in inches and dpi must be finite positive values");
    }

    let plot = build_gsea_table_plot_data(ranks, pathways, results, gsea_param)?;
    let dpi_scale = options.dpi as f32 / 300.0;
    let row_height_px = scaled_px_i32(48.0, dpi_scale);
    let header_height_px = scaled_px_i32(34.0, dpi_scale);
    let axis_height_px = scaled_px_i32(30.0, dpi_scale);
    let content_height_px =
        header_height_px + (plot.row_count as i32 * row_height_px) + axis_height_px;
    let top_margin = scaled_px_i32(12.0, dpi_scale);
    let left_margin = scaled_px_i32(8.0, dpi_scale);
    let right_margin = scaled_px_i32(12.0, dpi_scale);
    let bottom_margin = scaled_px_i32(8.0, dpi_scale);
    let font = load_plot_font().map_err(|err| anyhow::anyhow!(err.clone()))?;
    let height_inches = options.height_inches.unwrap_or(
        ((content_height_px + top_margin + bottom_margin) as f64 / options.dpi as f64).max(0.7),
    );
    let target_pixel_height = inches_to_pixels(height_inches, options.dpi);
    if target_pixel_height < 180 {
        bail!("plot height must be at least 180 pixels");
    }

    let gap = scaled_px_i32(8.0, dpi_scale);
    let metric_gap = scaled_px_i32(4.0, dpi_scale);
    let metric_col_width = scaled_px_i32(66.0, dpi_scale);
    let layout_row_scale = 22.0f32 * dpi_scale;
    let max_label_width = plot
        .rows
        .iter()
        .map(|row| text_size(layout_row_scale, font, &row.display_name).0 as i32)
        .max()
        .unwrap_or(0);
    let metric_total_width = (3 * metric_col_width) + gap + (3 * metric_gap);
    let preferred_content_width =
        inches_to_pixels(options.width_inches, options.dpi) as i32 - left_margin - right_margin;
    let pathway_col_width = max_label_width + scaled_px_i32(24.0, dpi_scale);
    let preferred_barcode_width =
        (preferred_content_width - pathway_col_width - metric_total_width)
            .max(0)
            .min(scaled_px_i32(350.0, dpi_scale));
    let min_barcode_width = scaled_px_i32(220.0, dpi_scale);
    let barcode_col_width = preferred_barcode_width.max(min_barcode_width);
    let base_table_width = pathway_col_width + barcode_col_width + metric_total_width;
    let min_pixel_width = inches_to_pixels(options.width_inches, options.dpi) as i32;
    let target_pixel_width = (base_table_width + left_margin + right_margin)
        .max(min_pixel_width)
        .max(520) as u32;
    let extra_layout_width =
        target_pixel_width as i32 - (base_table_width + left_margin + right_margin);
    let pathway_extra = extra_layout_width
        .max(0)
        .min(scaled_px_i32(18.0, dpi_scale));
    let barcode_extra = extra_layout_width.max(0) - pathway_extra;
    let pathway_col_width = pathway_col_width + pathway_extra;
    let barcode_col_width = barcode_col_width + barcode_extra;
    let render_dpi_scale = dpi_scale * TABLE_RENDER_SUPERSAMPLE as f32;
    let render_left_margin = left_margin * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_top_margin = top_margin * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_gap = gap * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_metric_gap = metric_gap * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_pathway_col_width = pathway_col_width * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_barcode_col_width = barcode_col_width * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_metric_col_width = metric_col_width * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_row_height_px = row_height_px * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_header_height_px = header_height_px * TABLE_RENDER_SUPERSAMPLE as i32;
    let render_pixel_width = target_pixel_width * TABLE_RENDER_SUPERSAMPLE;
    let render_pixel_height = target_pixel_height * TABLE_RENDER_SUPERSAMPLE;

    let background = if options.transparent_background {
        TRANSPARENT
    } else {
        WHITE
    };
    let mut img = RgbaImage::from_pixel(render_pixel_width, render_pixel_height, background);

    let pathway_col_left = render_left_margin;
    let barcode_col_left = pathway_col_left + render_pathway_col_width + render_gap;
    let nes_col_left = barcode_col_left + render_barcode_col_width + render_metric_gap;
    let pval_col_left = nes_col_left + render_metric_col_width + render_metric_gap;
    let padj_col_left = pval_col_left + render_metric_col_width + render_metric_gap;

    let bar_color = Rgba([20, 20, 20, 255]);
    let row_bar_width = scaled_px_i32(3.0, render_dpi_scale).max(1);

    let header_scale = 26.0f32 * render_dpi_scale;
    let row_scale = 22.0f32 * render_dpi_scale;
    let axis_scale = 19.0f32 * render_dpi_scale;
    let header_y = render_top_margin;
    let header_text_y = header_y;

    draw_text_right_aligned(
        &mut img,
        font,
        pathway_col_left + render_pathway_col_width - scaled_px_i32(6.0, render_dpi_scale),
        header_text_y,
        header_scale,
        "Pathway",
        BLACK,
    );
    draw_text_centered(
        &mut img,
        font,
        barcode_col_left + render_barcode_col_width / 2,
        header_text_y,
        header_scale,
        "Gene ranks",
        BLACK,
    );
    for (left, label) in [
        (nes_col_left, "NES"),
        (pval_col_left, "pval"),
        (padj_col_left, "padj"),
    ] {
        draw_text_centered(
            &mut img,
            font,
            left + render_metric_col_width / 2,
            header_text_y,
            header_scale,
            label,
            BLACK,
        );
    }

    let axis_min = plot.stats_min.min(-1.0);
    let axis_max = plot.stats_max.max(1.0);
    let value_to_y = |row_top: i32, value: f64| -> f32 {
        row_top as f32
            + (((axis_max - value) / (axis_max - axis_min)) as f32 * render_row_height_px as f32)
    };
    let map_x = |rank: usize| -> f32 {
        barcode_col_left as f32
            + (rank as f32 / plot.rank_count.max(1) as f32) * render_barcode_col_width as f32
    };

    for (row_idx, row) in plot.rows.iter().enumerate() {
        let row_top =
            render_top_margin + render_header_height_px + row_idx as i32 * render_row_height_px;
        let row_center = row_top + render_row_height_px / 2;
        let row_text_y = row_center - scaled_px_i32(9.0, render_dpi_scale);

        draw_text_right_aligned(
            &mut img,
            font,
            pathway_col_left + render_pathway_col_width - scaled_px_i32(6.0, render_dpi_scale),
            row_text_y,
            row_scale,
            &row.display_name,
            BLACK,
        );

        for (&hit, &value) in row.hit_positions.iter().zip(row.hit_values.iter()) {
            let x = map_x(hit);
            let y0 = value_to_y(row_top, 0.0);
            let y1 = value_to_y(row_top, value);
            let top = y0.min(y1).round() as i32;
            let height = (y0 - y1).abs().round().max(1.0) as u32;
            let rect = Rect::at(x.round() as i32 - row_bar_width / 2, top)
                .of_size(row_bar_width as u32, height);
            draw_filled_rect_mut(&mut img, rect, bar_color);
        }

        draw_text_centered(
            &mut img,
            font,
            nes_col_left + render_metric_col_width / 2,
            row_text_y,
            row_scale,
            &format!("{:.2}", row.nes),
            BLACK,
        );
        draw_text_centered(
            &mut img,
            font,
            pval_col_left + render_metric_col_width / 2,
            row_text_y,
            row_scale,
            &format_scientific_value(row.pval),
            BLACK,
        );
        draw_text_centered(
            &mut img,
            font,
            padj_col_left + render_metric_col_width / 2,
            row_text_y,
            row_scale,
            &format_scientific_value(row.padj),
            BLACK,
        );
    }

    let axis_top =
        render_top_margin + render_header_height_px + plot.row_count as i32 * render_row_height_px;
    let axis_zero_y = axis_top as f32 + scaled_px_i32(5.0, render_dpi_scale) as f32;
    draw_thick_line_segment(
        &mut img,
        (barcode_col_left as f32, axis_zero_y),
        (
            (barcode_col_left + render_barcode_col_width) as f32,
            axis_zero_y,
        ),
        0,
        BLACK,
    );
    for &tick in &plot.x_ticks {
        let x = map_x(tick);
        draw_line_segment_mut(
            &mut img,
            (x, axis_zero_y),
            (x, axis_zero_y + scaled_px_i32(4.0, dpi_scale) as f32),
            BLACK,
        );
        draw_text_centered(
            &mut img,
            font,
            x.round() as i32,
            axis_top + scaled_px_i32(8.0, render_dpi_scale),
            axis_scale,
            &tick.to_string(),
            DARK_GRAY,
        );
    }

    let final_img = if TABLE_RENDER_SUPERSAMPLE > 1 {
        resize(
            &img,
            target_pixel_width,
            target_pixel_height,
            FilterType::Lanczos3,
        )
    } else {
        img
    };
    save_png_with_dpi(&final_img, output_path, options.dpi)?;
    Ok(())
}
