use std::path::PathBuf;

use torcular_display::Viewport;

fn corpus(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../refs/engines/pdf.js/test/pdfs")
        .join(name);
    path.exists().then_some(path)
}

#[test]
fn transparency_pages_render_close_to_the_cpu() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the transparency test");
        return;
    };
    for name in [
        "alphatrans.pdf",
        "knockout_smask.pdf",
        "nonisolated_blend_smask.pdf",
        "perf_transparency_alpha.pdf",
        "perf_images_stencil_masks.pdf",
        "blendmode.pdf",
        "knockout_blend_multiply.pdf",
        "colorkeymask.pdf",
        "jpx_smaskindata.pdf",
    ] {
        let Some(path) = corpus(name) else {
            eprintln!("{name} not available; skipping");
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
        if interpreter.run_page(&document, page.object_id).is_err() {
            continue;
        }
        let (_, list) = interpreter.finish_page();
        let viewport = Viewport::from_page_box(&page.page_box, 72.0);
        let (width, height) = (viewport.pixel_width(), viewport.pixel_height());
        let frame = gpu.render(&list, width, height, viewport.transform());
        let Ok(pixmap) = torcular_render::render(&list, &viewport) else {
            continue;
        };
        let (w, h) = (width as usize, height as usize);
        let step = 4usize;
        let mut a = Vec::new();
        let mut b = Vec::new();
        for y in (0..h - step).step_by(step) {
            for x in (0..w - step).step_by(step) {
                let mut sum_cpu = 0.0;
                let mut sum_gpu = 0.0;
                for dy in 0..step {
                    for dx in 0..step {
                        let index = (y + dy) * w + x + dx;
                        let cpu = &pixmap.data()[index * 4..index * 4 + 4];
                        let alpha = u32::from(cpu[3]);
                        let value = (u32::from(cpu[0]) + u32::from(cpu[1]) + u32::from(cpu[2])) / 3;
                        sum_cpu += ((value * alpha + 255 * (255 - alpha)) / 255) as f32;
                        let gpu = &frame.rgba[index * 4..index * 4 + 4];
                        let alpha = u32::from(gpu[3]);
                        let value = (u32::from(gpu[0]) + u32::from(gpu[1]) + u32::from(gpu[2])) / 3;
                        sum_gpu += ((value * alpha + 255 * (255 - alpha)) / 255) as f32;
                    }
                }
                a.push(sum_cpu / (step * step) as f32);
                b.push(sum_gpu / (step * step) as f32);
            }
        }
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
        eprintln!(
            "{name}: mean {mean_diff:.2}, corr {corr:.3}, warnings {:?}",
            frame.warnings
        );
        assert!(mean_diff < 40.0, "{name}: mean {mean_diff:.2}");
        assert!(corr > 0.8, "{name}: correlation {corr:.3}");
    }
}
