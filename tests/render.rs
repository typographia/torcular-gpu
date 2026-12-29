use std::path::PathBuf;

use torcular_display::{BlendMode, DisplayList, DrawOp, PathSegment, Viewport};
use torcular_layout::{Point, Rect};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/a11y_160f.pdf")
}

fn luma_from_rgba(rgba: &[u8], width: usize, height: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(width * height);
    for index in 0..width * height {
        let offset = index * 4;
        let alpha = u32::from(rgba[offset + 3]);
        let value =
            (u32::from(rgba[offset]) + u32::from(rgba[offset + 1]) + u32::from(rgba[offset + 2]))
                / 3;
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
    assert!(
        mean_diff < 16.0,
        "coarse luma difference {mean_diff:.1}/255"
    );
    assert!(corr > 0.70, "coarse luma correlation {corr:.3}");
}

#[test]
fn gpu_image_pipeline_matches_the_cpu_raster() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the image comparison");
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
    let images: Vec<torcular_display::DrawOp> = list
        .ops
        .iter()
        .filter(|op| matches!(op, torcular_display::DrawOp::Image { .. }))
        .cloned()
        .collect();
    assert!(!images.is_empty(), "fixture has images");
    let image_list = torcular_display::DisplayList { ops: images };

    let viewport = torcular_display::Viewport::from_page_box(&page.page_box, 72.0);
    let (width, height) = (viewport.pixel_width(), viewport.pixel_height());
    let frame = gpu.render(&image_list, width, height, viewport.transform());
    let pixmap = torcular_render::render(&image_list, &viewport).expect("cpu image render");

    let (w, h) = (width as usize, height as usize);
    let mut gpu_luma = Vec::with_capacity(w * h);
    let mut cpu_luma = Vec::with_capacity(w * h);
    for (index, pixel) in pixmap.data().chunks_exact(4).enumerate() {
        let alpha = u32::from(pixel[3]);
        let value = (u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2])) / 3;
        cpu_luma.push(((value * alpha + 255 * (255 - alpha)) / 255) as f32);
        let offset = index * 4;
        let g = &frame.rgba[offset..offset + 4];
        let ga = u32::from(g[3]);
        let gv = (u32::from(g[0]) + u32::from(g[1]) + u32::from(g[2])) / 3;
        gpu_luma.push(((gv * ga + 255 * (255 - ga)) / 255) as f32);
    }
    let count = (w * h) as f32;
    let diff: f32 = cpu_luma
        .iter()
        .zip(&gpu_luma)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / count;
    eprintln!("gpu image: mean luma diff {diff:.2}");
    // A 24x17 px logo is dominated by antialiased edges, so compare its
    // geometry instead of its exact luma: every ink pixel must have the other
    // renderer's ink within one pixel.
    let ink = |values: &[f32]| -> Vec<(i32, i32)> {
        let mut points = Vec::new();
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                if values[(y * w as i32 + x) as usize] < 200.0 {
                    points.push((x, y));
                }
            }
        }
        points
    };
    let cpu_ink = ink(&cpu_luma);
    let gpu_ink = ink(&gpu_luma);
    eprintln!(
        "gpu image: {} cpu ink, {} gpu ink",
        cpu_ink.len(),
        gpu_ink.len()
    );
    assert!(gpu_ink.len() > 20, "image ink found");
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
    assert!(
        gpu_hit > 0.95,
        "only {:.0}% of GPU image ink near CPU ink",
        gpu_hit * 100.0
    );
    // Without MSAA the GPU leaves antialiased edge pixels lighter than the
    // CPU's, so a few CPU ink pixels have no neighbour; the GPU must never
    // invent ink away from the CPU's.
    assert!(
        cpu_hit > 0.8,
        "only {:.0}% of CPU image ink near GPU ink",
        cpu_hit * 100.0
    );
}

#[test]
fn gpu_snaps_unstroked_subpixel_fill_rectangles_like_cpu() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the rectangle snapping comparison");
        return;
    };
    let viewport = Viewport::from_page_box(&torcular_layout::PageBox::default(), 72.0);
    let (width, height) = (viewport.pixel_width(), viewport.pixel_height());
    let point = |x: f64, y: f64| Point {
        x: (x * 1_000_000.0) as i64,
        y: (y * 1_000_000.0) as i64,
    };
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let segments = vec![
            PathSegment::MoveTo(point(x0, y0)),
            PathSegment::LineTo(point(x1, y0)),
            PathSegment::LineTo(point(x1, y1)),
            PathSegment::LineTo(point(x0, y1)),
            PathSegment::Close,
        ];
        let bbox = Rect {
            left: (x0 * 1_000_000.0) as i64,
            bottom: (y0 * 1_000_000.0) as i64,
            right: (x1 * 1_000_000.0) as i64,
            top: (y1 * 1_000_000.0) as i64,
        };
        DisplayList {
            ops: vec![DrawOp::Path {
                segments,
                bbox,
                fill: Some([0.0, 0.0, 0.0, 1.0]),
                stroke: None,
                width: 0.0,
                stroke_style: None,
                even_odd: false,
                glyph: None,
                rect_aa: false,
                blend: BlendMode::Normal,
            }],
        }
    };
    for (x0, y0, x1, y1) in [
        (100.0, 100.0, 200.0, 100.1),
        (100.0, 100.0, 100.1, 200.0),
        (100.25, 100.25, 100.75, 100.75),
    ] {
        let list = rect(x0, y0, x1, y1);
        let frame = gpu.render(&list, width, height, viewport.transform());
        let cpu = torcular_render::render(&list, &viewport).expect("cpu render");
        let mut max_diff = 0u8;
        for (gpu_pixel, cpu_pixel) in frame.rgba.chunks_exact(4).zip(cpu.data().chunks_exact(4)) {
            for channel in 0..3 {
                max_diff = max_diff.max(gpu_pixel[channel].abs_diff(cpu_pixel[channel]));
            }
        }
        assert!(
            max_diff <= 1,
            "snapped rectangle ({x0},{y0})-({x1},{y1}) differs by {max_diff}"
        );
    }
}

#[test]
fn gpu_matches_cpu_on_exact_hairlines_and_convex_fills() {
    use torcular_display::{Affine, DrawOp, PathSegment};
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the hairline comparison");
        return;
    };
    let width = 64u32;
    let height = 48u32;
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        scale: 1.0,
        rotate: 0,
    };
    let point = |x: f64, y: f64| Point {
        x: (x * 1_000_000.0) as i64,
        y: (y * 1_000_000.0) as i64,
    };
    let polygon = |cx: f64, cy: f64, radius: f64, sides: usize, turn: f64| {
        let mut segments = Vec::new();
        for i in 0..sides {
            let angle = turn + i as f64 * std::f64::consts::TAU / sides as f64;
            let p = point(cx + radius * angle.cos(), cy + radius * angle.sin());
            if i == 0 {
                segments.push(PathSegment::MoveTo(p));
            } else {
                segments.push(PathSegment::LineTo(p));
            }
        }
        segments.push(PathSegment::Close);
        segments
    };
    let mut ops = Vec::new();
    // One polygon crosses the top and left edges to exercise hairline clipping.
    for i in 0..24 {
        let cx = -4.0 + (i % 6) as f64 * 12.3;
        let cy = 46.0 - (i / 6) as f64 * 11.4;
        let fill = [0.72, 0.27, 0.66, 0.25];
        let stroke = Box::new([0.02, 0.65, 0.46, 0.8]);
        let segments = polygon(cx, cy, 9.3, 5 + i % 3, i as f64 * 0.37);
        ops.push(DrawOp::Path {
            segments,
            bbox: Rect::new(-20_000_000, -20_000_000, 80_000_000, 70_000_000),
            fill: Some(fill),
            stroke: Some(stroke),
            width: 1.0,
            stroke_style: None,
            even_odd: false,
            glyph: None,
            rect_aa: true,
            blend: BlendMode::Normal,
        });
    }
    let list = DisplayList { ops };
    let cpu = torcular_render::render(&list, &viewport).expect("cpu render");
    let frame = gpu.render(
        &list,
        width,
        height,
        Affine::from_row(1.0, 0.0, 0.0, -1.0, 0.0, height as f32),
    );
    let mut max_diff = 0u8;
    let mut sum_diff = 0u64;
    for (gpu_pixel, cpu_pixel) in frame.rgba.chunks_exact(4).zip(cpu.data().chunks_exact(4)) {
        for channel in 0..3 {
            let diff = gpu_pixel[channel].abs_diff(cpu_pixel[channel]);
            max_diff = max_diff.max(diff);
            sum_diff += u64::from(diff);
        }
    }
    let mean_diff = sum_diff as f64 / (width * height * 3) as f64;
    assert!(
        max_diff <= 12 && mean_diff < 0.5,
        "hairline/convex fill differs from CPU: max={max_diff} mean={mean_diff:.3}"
    );
}
