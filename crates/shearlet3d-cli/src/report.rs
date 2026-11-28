//! Headless PNG/GIF/HTML rendering. Only display pixels are clipped/rounded.
use crate::io::{ensure_outputs, open_output, write_json};
use gif::{DisposalMethod, Encoder, Frame, Repeat};
use image::{Rgba, RgbaImage};
use ndarray::Array3;
use serde_json::{Value, json};
use shearlet3d_core::{Error, Result, metrics};
use std::{io::Write, path::Path};
fn serial(e: impl std::fmt::Display) -> Error {
    Error::Serialization(e.to_string())
}
fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// The same core f64 metric definitions are used for each frame and the entire volume.
pub fn quality(clean: &Array3<f64>, out: &Array3<f64>, range: f64) -> Result<Value> {
    let volume = metrics::measure(clean.view().into_dyn(), out.view().into_dyn(), range)?.to_json();
    let mut frames = Vec::with_capacity(clean.shape()[2]);
    for t in 0..clean.shape()[2] {
        frames.push(json!({"frame":t+1,"metrics":metrics::measure(clean.index_axis(ndarray::Axis(2),t).into_dyn(),out.index_axis(ndarray::Axis(2),t).into_dyn(),range)?.to_json()}));
    }
    Ok(
        json!({"volume":volume,"per_frame":frames,"data_range":range,"aggregation":"one MSE over all voxels; not the mean of frame PSNR"}),
    )
}
// Tiny embedded 5x7 uppercase display font: no system fonts or optional plotting tools.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 18, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        ':' => [0, 12, 12, 0, 12, 12, 0],
        '/' => [1, 2, 2, 4, 8, 8, 16],
        '=' => [0, 31, 0, 31, 0, 0, 0],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        ',' => [0, 0, 0, 0, 0, 4, 8],
        '[' => [14, 8, 8, 8, 8, 8, 14],
        ']' => [14, 2, 2, 2, 2, 2, 14],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        _ => [0; 7],
    }
}
fn text(img: &mut RgbaImage, x: u32, y: u32, s: &str) {
    for (i, c) in s.chars().enumerate() {
        for (r, bits) in glyph(c).iter().enumerate() {
            for k in 0..5 {
                if bits & (1 << (4 - k)) != 0 {
                    let xx = x + i as u32 * 6 + k;
                    let yy = y + r as u32;
                    if xx < img.width() && yy < img.height() {
                        img.put_pixel(xx, yy, Rgba([255, 255, 255, 255]));
                    }
                }
            }
        }
    }
}
fn canvas(
    clean: &Array3<f64>,
    noisy: &Array3<f64>,
    out: &Array3<f64>,
    reference: Option<&Array3<f64>>,
    frame_quality: &[Vec<(f64, f64)>],
    t: usize,
    range: f64,
    residual: f64,
    label: &str,
    crop: bool,
) -> Result<RgbaImage> {
    let h = clean.shape()[0];
    let w = clean.shape()[1];
    let (r0, r1, c0, c1) = if crop {
        (
            h / 4,
            (h - h / 4).max(h / 4 + 1),
            w / 4,
            (w - w / 4).max(w / 4 + 1),
        )
    } else {
        (0, h, 0, w)
    };
    let ph = (r1 - r0).max(64);
    let pw = (c1 - c0).max(160);
    // Letterbox display panels instead of stretching square pixels to fit metric labels.
    let scale = (pw as f64 / (c1 - c0) as f64).min(ph as f64 / (r1 - r0) as f64);
    let draw_w = (((c1 - c0) as f64 * scale).round() as usize).clamp(1, pw);
    let draw_h = (((r1 - r0) as f64 * scale).round() as usize).clamp(1, ph);
    let offset_x = (pw - draw_w) / 2;
    let offset_y = (ph - draw_h) / 2;
    let panels = if reference.is_some() { 4 } else { 3 };
    let width =
        u32::try_from(pw * panels).map_err(|_| Error::Overflow("report image width".into()))?;
    let height =
        u32::try_from(ph * 2 + 76).map_err(|_| Error::Overflow("report image height".into()))?;
    let mut img = RgbaImage::from_pixel(width, height, Rgba([20, 20, 20, 255]));
    text(
        &mut img,
        4,
        4,
        &format!(
            "FRAME {}/{} {} ROWS {}-{} COLS {}-{}",
            t + 1,
            clean.shape()[2],
            if crop {
                "CENTRAL-HALF CROP"
            } else {
                "FULL FRAME"
            },
            r0,
            r1 - 1,
            c0,
            c1 - 1
        ),
    );
    text(&mut img, 4, 15, label);
    let arrays = [
        Some(("CLEAN", clean)),
        Some(("NOISY", noisy)),
        reference.map(|r| ("REFERENCE", r)),
        Some(("RUST DENOISED", out)),
    ];
    for (p, (name, a)) in arrays.into_iter().flatten().enumerate() {
        let x = (p * pw) as u32;
        let y = 43u32;
        let (psnr, rmse) = frame_quality[p][t];
        text(&mut img, x + 3, 28, name);
        text(
            &mut img,
            x + 3,
            (ph + 47) as u32,
            &format!("PSNR {psnr:.2} RMSE {rmse:.2}"),
        );
        text(
            &mut img,
            x + 3,
            (ph + 58) as u32,
            &format!("RESIDUAL +/-{residual:.2}"),
        );
        for yy in 0..draw_h {
            for xx in 0..draw_w {
                let r = r0 + yy * (r1 - r0) / draw_h;
                let c = c0 + xx * (c1 - c0) / draw_w;
                let val = (a[[r, c, t]] / range * 255.0).clamp(0.0, 255.0).round() as u8;
                img.put_pixel(
                    x + (offset_x + xx) as u32,
                    y + (offset_y + yy) as u32,
                    Rgba([val, val, val, 255]),
                );
                let d = if residual > 0.0 {
                    ((a[[r, c, t]] - clean[[r, c, t]]) / residual).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let intensity = (d.abs() * 255.0).round() as u8;
                let color = if d >= 0.0 {
                    [intensity, 0, 0, 255]
                } else {
                    [0, 0, intensity, 255]
                };
                img.put_pixel(
                    x + (offset_x + xx) as u32,
                    (ph + 72 + offset_y + yy) as u32,
                    Rgba(color),
                );
            }
        }
    }
    Ok(img)
}
/// Render all GIF frames, representative PNGs, fixed central-half crops, and static HTML.
pub fn generate(
    dir: &Path,
    clean: &Array3<f64>,
    noisy: &Array3<f64>,
    out: &Array3<f64>,
    reference: Option<&Array3<f64>>,
    metrics: &Value,
    label: &str,
    range: f64,
    fps: Option<f64>,
    overwrite: bool,
) -> Result<()> {
    if !(range.is_finite() && range > 0.0) {
        return Err(Error::InvalidInput(
            "report data_range must be positive and finite".into(),
        ));
    }
    if clean.shape() != noisy.shape()
        || clean.shape() != out.shape()
        || reference.is_some_and(|r| r.shape() != clean.shape())
        || clean.is_empty()
    {
        return Err(Error::InvalidInput(
            "report arrays must have matching nonempty shapes".into(),
        ));
    }
    let t = clean.shape()[2];
    let mut selected = vec![0, t / 2usize, t - 1];
    if t >= 48 {
        selected.extend([23, 47]);
    }
    if t >= 192 {
        selected.extend([1, 95, 190, 191]);
    }
    selected.sort_unstable();
    selected.dedup();
    let mut names = vec![
        "comparison.gif".to_string(),
        "report.html".to_string(),
        "report-metadata.json".to_string(),
    ];
    for &f in &selected {
        names.push(format!("frame-{:04}.png", f + 1));
        names.push(format!("crop-{:04}.png", f + 1));
    }
    let paths = names.iter().map(|n| dir.join(n)).collect::<Vec<_>>();
    ensure_outputs(
        &paths.iter().map(|p| p.as_path()).collect::<Vec<_>>(),
        overwrite,
    )?;
    std::fs::create_dir_all(dir)?;
    let mut residual = 0.0f64;
    for a in [Some(noisy), Some(out), reference].into_iter().flatten() {
        for (&x, &y) in a.iter().zip(clean) {
            residual = residual.max((x - y).abs());
        }
    }
    let mut frame_quality = Vec::new();
    for a in [Some(clean), Some(noisy), reference, Some(out)]
        .into_iter()
        .flatten()
    {
        let mut frames = Vec::with_capacity(t);
        for f in 0..t {
            let m = metrics::measure(
                clean.index_axis(ndarray::Axis(2), f).into_dyn(),
                a.index_axis(ndarray::Axis(2), f).into_dyn(),
                range,
            )?;
            frames.push((m.psnr, m.rmse));
        }
        frame_quality.push(frames);
    }
    let frame_rate_origin = if fps.is_some() {
        "provided frame-rate metadata or explicit override"
    } else {
        "documented 30 FPS fallback"
    };
    let fps = fps.unwrap_or(30.0);
    if !fps.is_finite() || fps <= 0.0 {
        return Err(Error::InvalidInput(
            "frame rate must be positive and finite".into(),
        ));
    }
    for &f in &selected {
        for crop in [false, true] {
            let img = canvas(
                clean,
                noisy,
                out,
                reference,
                &frame_quality,
                f,
                range,
                residual,
                label,
                crop,
            )?;
            let name = format!("{}-{:04}.png", if crop { "crop" } else { "frame" }, f + 1);
            let mut file = std::io::BufWriter::new(open_output(&dir.join(name), overwrite)?);
            image::DynamicImage::ImageRgba8(img)
                .write_to(&mut file, image::ImageFormat::Png)
                .map_err(serial)?;
            file.flush()?;
        }
    }
    let file = std::io::BufWriter::new(open_output(&dir.join("comparison.gif"), overwrite)?);
    let mut first = Some(canvas(
        clean,
        noisy,
        out,
        reference,
        &frame_quality,
        0,
        range,
        residual,
        label,
        false,
    )?);
    let width = u16::try_from(first.as_ref().unwrap().width()).map_err(serial)?;
    let height = u16::try_from(first.as_ref().unwrap().height()).map_err(serial)?;
    let mut encoder = Encoder::new(file, width, height, &[]).map_err(serial)?;
    encoder.set_repeat(Repeat::Infinite).map_err(serial)?;
    let delay = ((100000.0 / fps).round().max(1.0) / 1000.0)
        .floor()
        .min(u16::MAX as f64) as u16;
    for f in 0..t {
        let img = if let Some(img) = first.take() {
            img
        } else {
            canvas(
                clean,
                noisy,
                out,
                reference,
                &frame_quality,
                f,
                range,
                residual,
                label,
                false,
            )?
        };
        let mut pixels = img.into_raw();
        let mut frame = Frame::from_rgba_speed(width, height, &mut pixels, 10);
        frame.delay = delay;
        frame.dispose = DisposalMethod::Background;
        encoder.write_frame(&frame).map_err(serial)?;
    }
    encoder.into_inner().map_err(serial)?.flush()?;
    let manifest = json!({"frame_count":t,"gif_frame_count":t,"frame_rate":fps,"frame_rate_origin":frame_rate_origin,"representative_frames_one_based":selected.iter().map(|f|f+1).collect::<Vec<_>>(),"display_range":[0.0,range],"residual_range":[-residual,residual],"crop":"fixed central half on each spatial axis","metrics_source":"raw floating arrays before display clipping or rounding","label":label});
    write_json(&dir.join("report-metadata.json"), &manifest, overwrite)?;
    let mut html = format!(
        "<!doctype html><meta charset=\"utf-8\"><title>Shearlet3D scientific report</title><style>body{{font:16px sans-serif;max-width:1200px;margin:auto;background:#fafafa}}img{{max-width:100%}}pre{{white-space:pre-wrap}}</style><h1>Shearlet3D scientific report</h1><p>{}</p><p>All {t} frames retained. Array order is [row,column,frame]: rows increase downward and columns rightward. PNG spatial ranges are zero-based; frame labels are one-based. Metrics use raw floating samples. Display range [0,{range}]. Residuals share one signed scale [-{residual:.4},{residual:.4}]. Only displayed pixels are clipped/rounded; raw observations and reconstructions are not modified by reporting.</p><img src=\"comparison.gif\" alt=\"Clean, noisy, denoised comparison for every frame\">",
        escape(label)
    );
    for &f in &selected {
        html.push_str(&format!("<h2>Frame {}</h2><img src=\"frame-{:04}.png\" alt=\"Full-frame comparison\"><img src=\"crop-{:04}.png\" alt=\"Fixed central-half crop\">",f+1,f+1,f+1));
    }
    html.push_str(&format!("<h2>Raw-sample metrics and provenance</h2><pre>{}</pre><p>The 2012 paper's separate video-enhancement routine is not included in this repository. This report implements fixed-multiplier hard-threshold denoising, not a new enhancement algorithm. <a href=\"https://doi.org/10.1109/TIP.2012.2183883\">Published paper</a>. The authors' published Barbara enhancement demonstrations: <a href=\"https://www.math.uh.edu/~dlabate/barbara.avi\">original</a>, <a href=\"https://www.math.uh.edu/~dlabate/barbara_wenhanced.avi\">wavelet enhancement</a>, <a href=\"https://www.math.uh.edu/~dlabate/barbara_shenhanced.avi\">3D shearlet enhancement</a>; these external videos are links, not redistributed assets or newly implemented functionality.</p>",escape(&serde_json::to_string_pretty(metrics).map_err(serial)?)));
    open_output(&dir.join("report.html"), overwrite)?.write_all(html.as_bytes())?;
    Ok(())
}
