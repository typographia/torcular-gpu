use std::path::PathBuf;
use std::time::Instant;

use torcular_display::Viewport;

fn corpus(name: &str) -> Option<PathBuf> {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        base.join("../../../refs/engines/pdf.js/test/pdfs")
            .join(name),
        base.join("../torcular-content/tests/fixtures").join(name),
    ];
    candidates.into_iter().find(|path| path.exists())
}

const PAGES: [&str; 17] = [
    "a11y_160f.pdf",
    "alphatrans.pdf",
    "blendmode.pdf",
    "colorkeymask.pdf",
    "jpx_smaskindata.pdf",
    "knockout_blend_multiply.pdf",
    "knockout_smask.pdf",
    "nonisolated_blend_smask.pdf",
    "perf_images_stencil_masks.pdf",
    "perf_transparency_alpha.pdf",
    "large_jpeg_downscale.pdf",
    "cmykjpeg.pdf",
    "perf_images_cmyk.pdf",
    "perf_images_scan_gray.pdf",
    "perf_images_flate_predictor.pdf",
    "perf_images_16bit.pdf",
    "freeculture.pdf",
];

/// Mean SSIM over an 11x11 Gaussian window, computed with separable blurs.
fn ssim(a: &[f32], b: &[f32], width: usize, height: usize) -> f64 {
    const RADIUS: usize = 5;
    let mut kernel = [0.0f32; 11];
    let mut sum = 0.0;
    for (index, value) in kernel.iter_mut().enumerate() {
        let x = index as f32 - RADIUS as f32;
        let weight = (-(x * x) / (2.0 * 1.5 * 1.5)).exp();
        *value = weight;
        sum += weight;
    }
    for value in &mut kernel {
        *value /= sum;
    }
    let blur = |plane: &[f32]| -> Vec<f32> {
        let mut horizontal = vec![0.0f32; plane.len()];
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0;
                for k in 0..=RADIUS * 2 {
                    let sx = (x as isize + k as isize - RADIUS as isize)
                        .clamp(0, width as isize - 1) as usize;
                    acc += kernel[k] * plane[y * width + sx];
                }
                horizontal[y * width + x] = acc;
            }
        }
        let mut out = vec![0.0f32; plane.len()];
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0;
                for k in 0..=RADIUS * 2 {
                    let sy = (y as isize + k as isize - RADIUS as isize)
                        .clamp(0, height as isize - 1) as usize;
                    acc += kernel[k] * horizontal[sy * width + x];
                }
                out[y * width + x] = acc;
            }
        }
        out
    };
    let square = |plane: &[f32]| {
        plane
            .iter()
            .map(|value| value * value)
            .collect::<Vec<f32>>()
    };
    let product = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).collect::<Vec<f32>>();
    let mu_a = blur(a);
    let mu_b = blur(b);
    let var_a = blur(&square(a));
    let var_b = blur(&square(b));
    let cov = blur(&product(a, b));
    let c1 = (0.01f64 * 255.0).powi(2);
    let c2 = (0.03f64 * 255.0).powi(2);
    let mut total = 0.0f64;
    for index in 0..a.len() {
        let mua = f64::from(mu_a[index]);
        let mub = f64::from(mu_b[index]);
        let va = f64::from(var_a[index]) - mua * mua;
        let vb = f64::from(var_b[index]) - mub * mub;
        let cab = f64::from(cov[index]) - mua * mub;
        let numerator = (2.0 * mua * mub + c1) * (2.0 * cab + c2);
        let denominator = (mua * mua + mub * mub + c1) * (va + vb + c2);
        total += numerator / denominator;
    }
    total / a.len() as f64
}

fn luma(rgba: &[u8]) -> Vec<f32> {
    rgba.chunks_exact(4)
        .map(|pixel| {
            let alpha = u32::from(pixel[3]);
            let value = (u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2])) / 3;
            ((value * alpha + 255 * (255 - alpha)) / 255) as f32
        })
        .collect()
}

#[test]
#[ignore = "manual SSIM measurement over the corpus; heavy in debug builds"]
fn corpus_ssim() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the SSIM measurement");
        return;
    };
    let only = std::env::var("TORCULAR_SSIM_ONLY").ok();
    let mut measured = 0;
    let mut below = Vec::new();
    let mut min = (1.0f64, String::new());
    let start = Instant::now();
    for name in PAGES {
        if let Some(only) = &only {
            if !name.contains(only.as_str()) {
                continue;
            }
        }
        let Some(path) = corpus(name) else {
            eprintln!("{name}: missing");
            continue;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let file = torcular_syntax::PdfFile::from_bytes(bytes);
        let Ok(document) = file.document() else {
            continue;
        };
        let Ok(info) = torcular_content::document_info(&document) else {
            continue;
        };
        let Some(page) = info.pages.first().cloned() else {
            continue;
        };
        let search = torcular_content::FontSearch::default();
        let mut interpreter = torcular_content::Interpreter::for_page_with_search(
            &document,
            page.object_id,
            page.index,
            page.page_box.clone(),
            &search,
        );
        // Compare like with like: the GPU receives outlines, so the CPU
        // reference must be generated from the same list.
        interpreter.set_paint_glyphs(false);
        if interpreter.run_page(&document, page.object_id).is_err() {
            continue;
        }
        let (_, list) = interpreter.finish_page();
        let viewport = Viewport::from_page_box(&page.page_box, 72.0);
        let (w, h) = (
            viewport.pixel_width() as usize,
            viewport.pixel_height() as usize,
        );
        let frame = gpu.render(&list, w as u32, h as u32, viewport.transform());
        let Ok(pixmap) = torcular_render::render(&list, &viewport) else {
            continue;
        };
        let page_start = Instant::now();
        let score = ssim(&luma(&frame.rgba), &luma(pixmap.data()), w, h);
        eprintln!(
            "{name}: SSIM {score:.4} ({}x{}, {:.1}s)",
            w,
            h,
            page_start.elapsed().as_secs_f32()
        );
        measured += 1;
        if score < 0.995 {
            below.push((name, score));
        }
        if score < min.0 {
            min = (score, name.to_string());
        }
    }
    eprintln!(
        "measured {measured} pages in {:.1}s; min {:.4} ({}); below 0.995: {}",
        start.elapsed().as_secs_f32(),
        min.0,
        min.1,
        below.len()
    );
    for (name, score) in &below {
        eprintln!("  {name}: {score:.4}");
    }
    // The 0.995 exit gate is not met yet; the floor catches regressions while
    // the table shows where the remaining gaps are.
    if only.is_none() {
        assert!(
            measured >= 14,
            "expected at least 14 pages, measured {measured}"
        );
    }
    assert!(min.0 >= 0.70, "page {} dropped to {:.4}", min.1, min.0);
}
