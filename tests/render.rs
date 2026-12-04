use std::path::PathBuf;

use torcular_display::Viewport;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../torcular-content/tests/fixtures/a11y_160f.pdf")
}

fn luma_from_rgba(rgba: &[u8], width: usize, height: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(width * height);
    for index in 0..width * height {
        let offset = index * 4;
        let alpha = u32::from(rgba[offset + 3]);
        let value = (u32::from(rgba[offset]) + u32::from(rgba[offset + 1]) + u32::from(rgba[offset + 2])) / 3;
        out.push(((value * alpha + 255 * (255 - alpha)) / 255) as f32);
    }
    out
}

fn coarse(values: &[f32], width: usize, height: usize) -> Vec<f32> {
    let step = 4usize;
    let mut out = Vec::new();
    for y in (0..height - step).step_by(step) {
        for x in (0..width - step).step_by(step) {
            let mut sum = 0.0;
            for dy in 0..step {
                for dx in 0..step {
                    sum += values[(y + dy) * width + x + dx];
                }
            }
            out.push(sum / (step * step) as f32);
        }
    }
    out
}

#[test]
fn gpu_render_matches_the_cpu_raster_coarsely() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the GPU comparison");
        return;
    };

    let bytes = std::fs::read(fixture()).expect("fixture");
    let file = torcular_syntax::PdfFile::from_bytes(bytes);
    let document = file.document().expect("document");
    let info = torcular_content::document_info(&document).expect("page tree");
    let page = info.pages[0].clone();
    let search = torcular_content::FontSearch::default();
    let mut interpreter = torcular_content::Interpreter::for_page_with_search(
        &document,
        page.object_id,
        page.index,
        page.page_box.clone(),
        &search,
    );
    interpreter
        .run_page(&document, page.object_id)
        .expect("interpret page");
    let (_, list) = interpreter.finish_page();

    let viewport = Viewport::from_page_box(&page.page_box, 72.0);
    let (width, height) = (viewport.pixel_width(), viewport.pixel_height());
    let frame = gpu.render(&list, width, height, viewport.transform());
    assert_eq!(frame.width, width);
    assert_eq!(frame.height, height);

    let pixmap = torcular_render::render(&list, &viewport).expect("cpu render");
    // The CPU pixmap is premultiplied; composite it on white like the GPU
    // clear colour.
    let mut cpu = Vec::with_capacity((width * height * 4) as usize);
    for pixel in pixmap.data().chunks_exact(4) {
        let alpha = u32::from(pixel[3]);
        let channel = |value: u8| (u32::from(value) + 255 * (255 - alpha) / 255).min(255) as u8;
        cpu.extend_from_slice(&[channel(pixel[0]), channel(pixel[1]), channel(pixel[2]), 255]);
    }

    let (w, h) = (width as usize, height as usize);
    let a = coarse(&luma_from_rgba(&cpu, w, h), w, h);
    let b = coarse(&luma_from_rgba(&frame.rgba, w, h), w, h);
    assert_eq!(a.len(), b.len());
    let count = a.len() as f32;
    let (mut diff, mut mean_a, mut mean_b) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(&b) {
        diff += (x - y).abs();
        mean_a += x;
        mean_b += y;
    }
    let mean_diff = diff / count;
    mean_a /= count;
    mean_b /= count;
    let (mut cov, mut var_a, mut var_b) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(&b) {
        let dx = x - mean_a;
        let dy = y - mean_b;
        cov += dx * dy;
        var_a += dx * dx;
        var_b += dy * dy;
    }
    let corr = cov / (var_a.sqrt() * var_b.sqrt()).max(1.0);
    eprintln!("gpu vs cpu: mean_diff={mean_diff:.2} corr={corr:.3} size={width}x{height}");
    assert!(mean_diff < 16.0, "coarse luma difference {mean_diff:.1}/255");
    assert!(corr > 0.70, "coarse luma correlation {corr:.3}");
}
