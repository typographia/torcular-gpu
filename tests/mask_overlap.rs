use std::path::PathBuf;

use torcular_display::{BlendMode, DisplayList, DrawOp, PathSegment};
use torcular_layout::{Point, Rect};

fn rect_path(left: f32, bottom: f32, right: f32, top: f32) -> Vec<PathSegment> {
    let p = |x: f32, y: f32| Point {
        x: (x * 1.0e6) as i64,
        y: (y * 1.0e6) as i64,
    };
    vec![
        PathSegment::MoveTo(p(left, bottom)),
        PathSegment::LineTo(p(right, bottom)),
        PathSegment::LineTo(p(right, top)),
        PathSegment::LineTo(p(left, top)),
        PathSegment::Close,
    ]
}

fn red_page(width: f32, height: f32) -> DrawOp {
    DrawOp::Path {
        segments: rect_path(0.0, 0.0, width, height),
        bbox: Rect {
            left: 0,
            bottom: 0,
            right: (width * 1.0e6) as i64,
            top: (height * 1.0e6) as i64,
        },
        fill: Some([1.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    }
}

fn mask_op(source: &DrawOp, x: f32, y: f32, colour: [f32; 4]) -> DrawOp {
    let DrawOp::Image { image, matrix, .. } = source else {
        unreachable!();
    };
    let mut matrix = *matrix;
    let width = matrix[0];
    let height = matrix[3];
    matrix[4] = x;
    matrix[5] = y;
    DrawOp::Image {
        bbox: Rect {
            left: (x * 1.0e6) as i64,
            bottom: (y * 1.0e6) as i64,
            right: ((x + width) * 1.0e6) as i64,
            top: ((y + height) * 1.0e6) as i64,
        },
        image: image.clone(),
        matrix,
        tint: Some(colour),
        ink: None,
        intent: 0,
        bpc: None,
        alpha: 1.0,
        blend: BlendMode::Normal,
    }
}

/// Diagnostic: the CPU composite at overlapping stencil tiles reaches values
/// (cyan where blue and green overlap) that source-over of the two tints
/// cannot produce, so pdfium's mask painting is not source-over.  Ignored
/// because the assertion records the current gap, not a passing state.
#[test]
#[ignore = "diagnostic: records the stencil composite gap"]
fn two_overlapping_stencils_composite_like_the_cpu() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no adapter; skipping");
        return;
    };
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../refs/engines/pdf.js/test/pdfs/perf_images_stencil_masks.pdf");
    if !path.exists() {
        eprintln!("missing corpus; skipping");
        return;
    }
    let bytes = std::fs::read(&path).expect("read");
    let file = torcular_syntax::PdfFile::from_bytes(bytes);
    let document = file.document().expect("doc");
    let info = torcular_content::document_info(&document).expect("info");
    let page_info = info.pages[0].clone();
    let search = torcular_content::FontSearch::default();
    let mut interpreter = torcular_content::Interpreter::for_page_with_search(
        &document,
        page_info.object_id,
        page_info.index,
        page_info.page_box.clone(),
        &search,
    );
    interpreter.set_paint_glyphs(false);
    interpreter
        .run_page(&document, page_info.object_id)
        .expect("run");
    let (_, list) = interpreter.finish_page();
    let Some(source) = list
        .ops
        .iter()
        .find(|op| matches!(op, DrawOp::Image { image, .. } if image.image_mask))
        .cloned()
    else {
        eprintln!("no mask; skipping");
        return;
    };
    let page = torcular_layout::PageBox {
        media: Rect {
            left: 0,
            bottom: 0,
            right: 20_000_000,
            top: 20_000_000,
        },
        crop: Rect {
            left: 0,
            bottom: 0,
            right: 20_000_000,
            top: 20_000_000,
        },
        rotate: 0,
        user_unit_micro: 1_000_000,
    };
    let list = DisplayList {
        ops: vec![
            red_page(20.0, 20.0),
            mask_op(&source, 2.0, 2.0, [0.0, 0.0, 1.0, 1.0]),
            // A single mask by itself, to read the tint back.
            mask_op(&source, 8.0, 8.0, [0.0, 1.0, 0.0, 1.0]),
        ],
    };
    let viewport = torcular_display::Viewport::from_page_box(&page, 72.0);
    let (w, h) = (
        viewport.pixel_width() as usize,
        viewport.pixel_height() as usize,
    );
    let frame = gpu.render(&list, w as u32, h as u32, viewport.transform());
    let pixmap = torcular_render::render(&list, &viewport).expect("cpu render");
    let mut cpu = Vec::new();
    for pixel in pixmap.data().chunks_exact(4) {
        let a = u32::from(pixel[3]);
        let c = |v: u8| (u32::from(v) + 255 * (255 - a) / 255).min(255) as u8;
        cpu.extend_from_slice(&[c(pixel[0]), c(pixel[1]), c(pixel[2])]);
    }
    let mut worst = 0i32;
    let mut worst_at = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let g = (y * w + x) * 4;
            for c in 0..3 {
                let d = (i32::from(cpu[i + c]) - i32::from(frame.rgba[g + c])).abs();
                if d > worst {
                    worst = d;
                    worst_at = (x, y);
                }
            }
        }
    }
    let (x, y) = worst_at;
    let i = (y * w + x) * 3;
    let g = (y * w + x) * 4;
    eprintln!(
        "worst {worst} at {worst_at:?}: cpu {:?} gpu {:?}",
        &cpu[i..i + 3],
        &frame.rgba[g..g + 3]
    );
    // Sample the single blue tile away from the other mask.
    let sample = (4usize, 16usize);
    let si = (sample.1 * w + sample.0) * 3;
    let sg = (sample.1 * w + sample.0) * 4;
    eprintln!(
        "single blue at {sample:?}: cpu {:?} gpu {:?}",
        &cpu[si..si + 3],
        &frame.rgba[sg..sg + 3]
    );
    for y in 0..h {
        let mut line = String::new();
        let mut gline = String::new();
        for x in 0..w {
            let i = (y * w + x) * 3;
            let g = (y * w + x) * 4;
            line.push(match (cpu[i], cpu[i + 1], cpu[i + 2]) {
                (255, 0, 0) => 'R',
                (0, 0, 255) => 'B',
                (0, 255, 0) => 'G',
                (0, 255, 255) => 'C',
                _ => '?',
            });
            gline.push(
                match (frame.rgba[g], frame.rgba[g + 1], frame.rgba[g + 2]) {
                    (255, 0, 0) => 'R',
                    (0, 0, 255) => 'B',
                    (0, 255, 0) => 'G',
                    (0, 255, 255) => 'C',
                    _ => '?',
                },
            );
        }
        eprintln!("{line}   {gline}");
    }
    assert!(worst <= 8, "worst channel difference {worst}");
}
