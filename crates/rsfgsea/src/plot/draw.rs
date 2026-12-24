//! Drawing primitives, fonts and PNG output.

use ab_glyph::FontArc;
use anyhow::Result;
use image::imageops::rotate270;
use image::{Rgba, RgbaImage};
use imageproc::drawing::{draw_antialiased_line_segment_mut, draw_text_mut, text_size};
use imageproc::pixelops::interpolate;
use png::{BitDepth, ColorType, Encoder, PixelDimensions, Unit};
use std::fs;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::OnceLock;

pub(super) const WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);

pub(super) const TRANSPARENT: Rgba<u8> = Rgba([255, 255, 255, 0]);

pub(super) const BLACK: Rgba<u8> = Rgba([0, 0, 0, 255]);

pub(super) const DARK_GRAY: Rgba<u8> = Rgba([70, 70, 70, 255]);

pub(super) const LIGHT_GRAY: Rgba<u8> = Rgba([230, 230, 230, 255]);

pub(super) const GREEN: Rgba<u8> = Rgba([0, 180, 0, 255]);

pub(super) const RED: Rgba<u8> = Rgba([220, 40, 40, 255]);

pub(super) const GRID_MIN_GRAY: u8 = 160;

pub(super) const GRID_MAX_GRAY: u8 = 230;

pub(super) static PLOT_FONT: OnceLock<Result<FontArc, String>> = OnceLock::new();

pub(super) fn save_png_with_dpi<P: AsRef<Path>>(
    img: &RgbaImage,
    output_path: P,
    dpi: u32,
) -> Result<()> {
    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);
    let mut encoder = Encoder::new(writer, img.width(), img.height());
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_pixel_dims(Some(PixelDimensions {
        xppu: dpi_to_pixels_per_meter(dpi),
        yppu: dpi_to_pixels_per_meter(dpi),
        unit: Unit::Meter,
    }));

    let mut png_writer = encoder.write_header()?;
    png_writer.write_image_data(img.as_raw())?;
    Ok(())
}

pub(super) fn dpi_to_pixels_per_meter(dpi: u32) -> u32 {
    ((dpi as f64 / 0.0254).round() as u32).max(1)
}

pub(super) fn inches_to_pixels(inches: f64, dpi: u32) -> u32 {
    ((inches * dpi as f64).round() as u32).max(1)
}

pub(super) fn scaled_px_i32(px_at_300dpi: f32, dpi_scale: f32) -> i32 {
    (px_at_300dpi * dpi_scale).round() as i32
}

pub(super) fn grid_color_for_dpi(dpi: u32) -> Rgba<u8> {
    let t = ((dpi as f32 - 300.0) / (1200.0 - 300.0)).clamp(0.0, 1.0);
    let gray =
        (GRID_MAX_GRAY as f32 + (GRID_MIN_GRAY as f32 - GRID_MAX_GRAY as f32) * t).round() as u8;
    Rgba([gray, gray, gray, 255])
}

pub(super) fn load_plot_font() -> std::result::Result<&'static FontArc, &'static String> {
    let result = PLOT_FONT.get_or_init(|| {
        if let Ok(font) =
            FontArc::try_from_slice(include_bytes!("../../assets/fonts/InterVariable.ttf"))
        {
            return Ok(font);
        }

        let candidates = [
            std::env::var("RSFGSEA_PLOT_FONT").ok(),
            Some("C:/Windows/Fonts/segoeui.ttf".to_string()),
            Some("C:/Windows/Fonts/arial.ttf".to_string()),
            Some("/Library/Fonts/Arial.ttf".to_string()),
            Some("/System/Library/Fonts/Supplemental/Arial.ttf".to_string()),
            Some("/System/Library/Fonts/Supplemental/Arial Unicode.ttf".to_string()),
            Some("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf".to_string()),
            Some("/usr/share/fonts/fonts-go/Go-Regular.ttf".to_string()),
            Some("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf".to_string()),
        ];

        for path in candidates.into_iter().flatten() {
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            if let Ok(font) = FontArc::try_from_vec(bytes) {
                return Ok(font);
            }
        }

        Err(
            "failed to load a plotting font; set RSFGSEA_PLOT_FONT to a readable .ttf/.otf file"
                .to_string(),
        )
    });

    match result {
        Ok(font) => Ok(font),
        Err(err) => Err(err),
    }
}

pub(super) fn draw_text(
    img: &mut RgbaImage,
    font: &FontArc,
    x: i32,
    y: i32,
    scale: f32,
    text: &str,
    color: Rgba<u8>,
) {
    draw_text_mut(img, color, x, y, scale, font, text);
}

pub(super) fn draw_text_centered(
    img: &mut RgbaImage,
    font: &FontArc,
    center_x: i32,
    y: i32,
    scale: f32,
    text: &str,
    color: Rgba<u8>,
) {
    let (width, _) = text_size(scale, font, text);
    let start_x = center_x - width as i32 / 2;
    draw_text_mut(img, color, start_x, y, scale, font, text);
}

pub(super) fn draw_text_right_aligned(
    img: &mut RgbaImage,
    font: &FontArc,
    right_x: i32,
    y: i32,
    scale: f32,
    text: &str,
    color: Rgba<u8>,
) {
    let (width, _) = text_size(scale, font, text);
    let start_x = right_x - width as i32;
    draw_text_mut(img, color, start_x, y, scale, font, text);
}

pub(super) fn draw_thick_line_segment(
    img: &mut RgbaImage,
    start: (f32, f32),
    end: (f32, f32),
    thickness: i32,
    color: Rgba<u8>,
) {
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    let length = (dx * dx + dy * dy).sqrt();
    if length <= f32::EPSILON {
        draw_antialiased_line_segment_mut(
            img,
            (start.0.round() as i32, start.1.round() as i32),
            (end.0.round() as i32, end.1.round() as i32),
            color,
            interpolate,
        );
        return;
    }

    let normal_x = -dy / length;
    let normal_y = dx / length;
    for offset in -thickness..=thickness {
        let offset = offset as f32;
        let offset_x = normal_x * offset;
        let offset_y = normal_y * offset;
        draw_antialiased_line_segment_mut(
            img,
            (
                (start.0 + offset_x).round() as i32,
                (start.1 + offset_y).round() as i32,
            ),
            (
                (end.0 + offset_x).round() as i32,
                (end.1 + offset_y).round() as i32,
            ),
            color,
            interpolate,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_dotted_horizontal_line(
    img: &mut RgbaImage,
    x0: f32,
    x1: f32,
    y: f32,
    thickness: i32,
    dash_len: f32,
    gap_len: f32,
    color: Rgba<u8>,
) {
    let mut x = x0;
    while x < x1 {
        let dash_end = (x + dash_len).min(x1);
        draw_thick_line_segment(img, (x, y), (dash_end, y), thickness, color);
        x = dash_end + gap_len;
    }
}

pub(super) fn draw_vertical_text_centered(
    img: &mut RgbaImage,
    font: &FontArc,
    center_x: i32,
    center_y: i32,
    scale: f32,
    text: &str,
    color: Rgba<u8>,
) {
    let (width, height) = text_size(scale, font, text);
    if width == 0 || height == 0 {
        return;
    }

    let padding = 8u32;
    let mut text_img = RgbaImage::from_pixel(
        width + padding * 2,
        height + padding * 2,
        Rgba([0, 0, 0, 0]),
    );
    draw_text_mut(
        &mut text_img,
        color,
        padding as i32,
        padding as i32,
        scale,
        font,
        text,
    );

    let rotated = rotate270(&text_img);
    let start_x = center_x - rotated.width() as i32 / 2;
    let start_y = center_y - rotated.height() as i32 / 2;
    overlay_rgba(img, &rotated, start_x, start_y);
}

pub(super) fn overlay_rgba(dst: &mut RgbaImage, src: &RgbaImage, x: i32, y: i32) {
    for (sx, sy, pixel) in src.enumerate_pixels() {
        let dx = x + sx as i32;
        let dy = y + sy as i32;
        if dx < 0 || dy < 0 || dx >= dst.width() as i32 || dy >= dst.height() as i32 {
            continue;
        }

        let alpha = pixel[3] as f32 / 255.0;
        if alpha <= 0.0 {
            continue;
        }

        let dst_px = dst.get_pixel_mut(dx as u32, dy as u32);
        for channel in 0..4 {
            let bg = dst_px[channel] as f32;
            let fg = pixel[channel] as f32;
            dst_px[channel] = ((fg * alpha) + (bg * (1.0 - alpha))).round() as u8;
        }
    }
}
