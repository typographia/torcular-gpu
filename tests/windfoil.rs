#![cfg(feature = "windfoil")]

use torcular_display::{Affine, BlendMode, DisplayList, DrawOp, PathSegment};
use torcular_gpu::windfoil::WindfoilRenderer;
use torcular_gpu::GpuRenderer;
use torcular_layout::{Point, Rect};

fn p(x: f32, y: f32) -> Point {
    Point {
        x: (x * 1.0e6) as i64,
        y: (y * 1.0e6) as i64,
    }
}

fn rect_path(left: f32, top: f32, right: f32, bottom: f32) -> Vec<PathSegment> {
    vec![
        PathSegment::MoveTo(p(left, top)),
        PathSegment::LineTo(p(right, top)),
        PathSegment::LineTo(p(right, bottom)),
        PathSegment::LineTo(p(left, bottom)),
        PathSegment::Close,
    ]
}

fn circle_path(cx: f32, cy: f32, r: f32) -> Vec<PathSegment> {
    let k = 0.552_284_8 * r;
    vec![
        PathSegment::MoveTo(p(cx + r, cy)),
        PathSegment::CubicTo {
            control1: p(cx + r, cy + k),
            control2: p(cx + k, cy + r),
            to: p(cx, cy + r),
        },
        PathSegment::CubicTo {
            control1: p(cx - k, cy + r),
            control2: p(cx - r, cy + k),
            to: p(cx - r, cy),
        },
        PathSegment::CubicTo {
            control1: p(cx - r, cy - k),
            control2: p(cx - k, cy - r),
            to: p(cx, cy - r),
        },
        PathSegment::CubicTo {
            control1: p(cx + k, cy - r),
            control2: p(cx + r, cy - k),
            to: p(cx + r, cy),
        },
        PathSegment::Close,
    ]
}

fn fill(segments: Vec<PathSegment>, colour: [f32; 4], even_odd: bool) -> DrawOp {
    let mut left = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut top = f32::INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for segment in &segments {
        let points = match segment {
            PathSegment::MoveTo(q) | PathSegment::LineTo(q) => vec![*q],
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => vec![*control1, *control2, *to],
            PathSegment::Close => Vec::new(),
        };
        for point in points {
            let (x, y) = (point.x as f32 / 1.0e6, point.y as f32 / 1.0e6);
            left = left.min(x);
            right = right.max(x);
            top = top.min(y);
            bottom = bottom.max(y);
        }
    }
    DrawOp::Path {
        segments,
        bbox: Rect {
            left: (left * 1.0e6) as i64,
            bottom: (top * 1.0e6) as i64,
            right: (right * 1.0e6) as i64,
            top: (bottom * 1.0e6) as i64,
        },
        fill: Some(colour),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    }
}

fn luma_buf(rgba: &[u8]) -> Vec<f32> {
    rgba.chunks_exact(4)
        .map(|pixel| (u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2])) as f32 / 3.0)
        .collect()
}

#[test]
fn windfoil_fills_match_lyon_and_cpu_shape() {
    let Some(windfoil) = WindfoilRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping windfoil test");
        return;
    };
    let Some(lyon) = GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping windfoil test");
        return;
    };
    let list = DisplayList {
        ops: vec![
            fill(rect_path(8.0, 8.0, 88.0, 40.0), [0.0, 0.0, 0.0, 1.0], false),
            fill(circle_path(32.0, 62.0, 20.0), [1.0, 0.0, 0.0, 1.0], false),
            fill(circle_path(62.0, 62.0, 22.0), [0.0, 0.0, 1.0, 0.5], false),
        ],
    };
    let (width, height) = (96u32, 96u32);
    let frame = windfoil.render(&list, width, height, Affine::IDENTITY);
    let reference = lyon.render(&list, width, height, Affine::IDENTITY);
    assert!(
        frame.warnings.is_empty(),
        "unexpected warnings: {:?}",
        frame.warnings
    );
    assert_eq!(frame.rgba.len(), (width * height * 4) as usize);

    let a = luma_buf(&frame.rgba);
    let b = luma_buf(&reference.rgba);
    let mean_diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
    let max_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!("windfoil vs lyon: mean_diff={mean_diff:.3} max_diff={max_diff:.1}");

    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let offset = (y * width as usize + x) * 4;
        [
            frame.rgba[offset],
            frame.rgba[offset + 1],
            frame.rgba[offset + 2],
            frame.rgba[offset + 3],
        ]
    };
    let paper = pixel(1, 1);
    assert_eq!(paper, [255, 255, 255, 255], "paper is white");
    let black = pixel(20, 20);
    assert!(
        black[0] <= 2 && black[1] <= 2 && black[2] <= 2,
        "black rect got {black:?}"
    );
    let red = pixel(32, 62);
    assert!(
        red[0] >= 252 && red[1] <= 3 && red[2] <= 3,
        "red circle got {red:?}"
    );
    let blue_half = pixel(62, 62);
    assert!(
        blue_half == [128, 128, 255, 255] || blue_half == [127, 127, 255, 255],
        "50% blue over white got {blue_half:?}"
    );
    assert!(mean_diff < 6.0, "windfoil vs lyon mean diff {mean_diff}");
}

#[test]
fn windfoil_honours_even_odd_rings() {
    let Some(windfoil) = WindfoilRenderer::new() else {
        return;
    };
    let mut ring = circle_path(48.0, 48.0, 34.0);
    ring.extend(circle_path(48.0, 48.0, 16.0));
    let list = DisplayList {
        ops: vec![fill(ring, [0.0, 0.0, 0.0, 1.0], true)],
    };
    let frame = windfoil.render(&list, 96, 96, Affine::IDENTITY);
    let at = |x: usize, y: usize| frame.rgba[(y * 96 + x) * 4];
    assert_eq!(at(48, 20), 0, "ring band is inked");
    assert_eq!(at(48, 48), 255, "hole is blank with even-odd");
    assert_eq!(at(2, 48), 255, "outside is blank");
}

#[test]
fn windfoil_respects_translation_and_scale() {
    let Some(windfoil) = WindfoilRenderer::new() else {
        return;
    };
    let Some(lyon) = GpuRenderer::new() else {
        return;
    };
    let list = DisplayList {
        ops: vec![fill(
            circle_path(10.0, 10.0, 6.0),
            [0.0, 0.5, 0.0, 1.0],
            false,
        )],
    };
    let transform = Affine::from_row(2.5, 0.0, 0.0, 2.5, 12.0, 18.0);
    let frame = windfoil.render(&list, 80, 80, transform);
    let reference = lyon.render(&list, 80, 80, transform);
    let a = luma_buf(&frame.rgba);
    let b = luma_buf(&reference.rgba);
    let mean_diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
    assert!(
        mean_diff < 6.0,
        "transformed windfoil vs lyon mean diff {mean_diff}"
    );
    let at = |x: usize, y: usize| frame.rgba[(y * 80 + x) * 4];
    assert!(at(37, 43) < 10, "scaled circle centre is inked");
    assert_eq!(at(2, 2), 255, "outside stays white");
}

#[test]
#[ignore = "manual frame-time comparison"]
fn windfoil_vs_lyon_frame_time() {
    let Some(windfoil) = WindfoilRenderer::new() else {
        return;
    };
    let Some(lyon) = GpuRenderer::new() else {
        return;
    };
    let mut ops = Vec::new();
    for index in 0..64 {
        let x = 12.0 + (index % 8) as f32 * 28.0;
        let y = 12.0 + (index / 8) as f32 * 28.0;
        let colour = [
            (index % 5) as f32 / 5.0,
            (index % 3) as f32 / 3.0,
            (index % 7) as f32 / 7.0,
            0.8,
        ];
        ops.push(fill(circle_path(x, y, 9.0), colour, false));
    }
    let list = DisplayList { ops };
    let (w, h) = (256u32, 256u32);
    let start = std::time::Instant::now();
    for _ in 0..10 {
        let _ = windfoil.render(&list, w, h, Affine::IDENTITY);
    }
    let windfoil_ms = start.elapsed().as_secs_f64() * 1000.0 / 10.0;
    let start = std::time::Instant::now();
    for _ in 0..10 {
        let _ = lyon.render(&list, w, h, Affine::IDENTITY);
    }
    let lyon_ms = start.elapsed().as_secs_f64() * 1000.0 / 10.0;
    eprintln!("windfoil {windfoil_ms:.2} ms/frame vs lyon {lyon_ms:.2} ms/frame (256x256, 64 circles, readback included)");
}
