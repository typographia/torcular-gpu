use std::path::PathBuf;

use torcular_display::Viewport;

fn corpus(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../refs/engines/pdf.js/test/pdfs")
        .join(name);
    path.exists().then_some(path)
}

fn image_only(path: &PathBuf) -> Option<(torcular_display::DisplayList, Viewport)> {
    let bytes = std::fs::read(path).ok()?;
    let file = torcular_syntax::PdfFile::from_bytes(bytes);
    let document = file.document().ok()?;
    let info = torcular_content::document_info(&document).ok()?;
    let page = info.pages.first()?.clone();
    let search = torcular_content::FontSearch::default();
    let mut interpreter = torcular_content::Interpreter::for_page_with_search(
        &document,
        page.object_id,
        page.index,
        page.page_box.clone(),
        &search,
    );
    interpreter.run_page(&document, page.object_id).ok()?;
    let (_, list) = interpreter.finish_page();
    let images: Vec<torcular_display::DrawOp> = list
        .ops
        .iter()
        .filter(|op| matches!(op, torcular_display::DrawOp::Image { .. }))
        .cloned()
        .collect();
    if images.is_empty() {
        return None;
    }
    let viewport = Viewport::from_page_box(&page.page_box, 72.0);
    Some((torcular_display::DisplayList { ops: images }, viewport))
}

#[test]
fn photo_textures_land_on_the_cpu_ink() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the photo comparison");
        return;
    };
    for name in [
        "large_jpeg_downscale.pdf",
        "images.pdf",
        // cmykjpeg.pdf also renders correctly but costs a minute of CPU ICC
        // conversion; the page-level test covers CMYK through the same path.
    ] {
        let Some(path) = corpus(name) else {
            eprintln!("{name} not available; skipping");
            continue;
        };
        let Some((list, viewport)) = image_only(&path) else {
            eprintln!("{name} has no images; skipping");
            continue;
        };
        let (width, height) = (viewport.pixel_width(), viewport.pixel_height());
        let frame = gpu.render(&list, width, height, viewport.transform());
        let pixmap = torcular_render::render(&list, &viewport).expect("cpu image render");
        let (w, h) = (width as usize, height as usize);
        let ink = |values: &[f32]| {
            let mut points = Vec::new();
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    if values[(y * w as i32 + x) as usize] < 240.0 {
                        points.push((x, y));
                    }
                }
            }
            points
        };
        let cpu_luma: Vec<f32> = pixmap
            .data()
            .chunks_exact(4)
            .map(|pixel| {
                let alpha = u32::from(pixel[3]);
                let value = (u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2])) / 3;
                ((value * alpha + 255 * (255 - alpha)) / 255) as f32
            })
            .collect();
        let gpu_luma: Vec<f32> = frame
            .rgba
            .chunks_exact(4)
            .map(|pixel| {
                let alpha = u32::from(pixel[3]);
                let value = (u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2])) / 3;
                ((value * alpha + 255 * (255 - alpha)) / 255) as f32
            })
            .collect();
        let cpu_ink = ink(&cpu_luma);
        let gpu_ink = ink(&gpu_luma);
        assert!(
            cpu_ink.len() > 1000,
            "{name}: expected a photo, got {} ink",
            cpu_ink.len()
        );
        let near = |points: &[(i32, i32)], targets: &[(i32, i32)]| {
            let mut hit = 0usize;
            for (x, y) in points {
                if targets
                    .iter()
                    .any(|(tx, ty)| (tx - x).abs() <= 1 && (ty - y).abs() <= 1)
                {
                    hit += 1;
                }
            }
            hit as f32 / points.len().max(1) as f32
        };
        let gpu_hit = near(&gpu_ink, &cpu_ink);
        let cpu_hit = near(&cpu_ink, &gpu_ink);
        let mean = cpu_luma
            .iter()
            .zip(&gpu_luma)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (w * h) as f32;
        eprintln!(
            "{name}: {} cpu ink, {} gpu ink, gpu_hit {gpu_hit:.3}, cpu_hit {cpu_hit:.3}, mean {mean:.2}",
            cpu_ink.len(),
            gpu_ink.len()
        );
        assert!(
            gpu_hit > 0.85,
            "{name}: only {:.0}% of GPU ink near CPU ink",
            gpu_hit * 100.0
        );
        assert!(
            cpu_hit > 0.85,
            "{name}: only {:.0}% of CPU ink near GPU ink",
            cpu_hit * 100.0
        );
    }
}
