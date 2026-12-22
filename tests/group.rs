use torcular_display::{Affine, BlendMode, DisplayList, DrawOp, PathSegment};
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

fn rect(left: i64, bottom: i64, right: i64, top: i64) -> Rect {
    Rect {
        left,
        bottom,
        right,
        top,
    }
}

fn black_square() -> DrawOp {
    DrawOp::Path {
        segments: rect_path(2.0, 2.0, 8.0, 8.0),
        bbox: rect(2_000_000, 2_000_000, 8_000_000, 8_000_000),
        fill: Some([0.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    }
}

#[test]
fn group_opacity_composites_through_an_offscreen_buffer() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the group test");
        return;
    };
    let group = DrawOp::Group {
        alpha: 0.5,
        blend: BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![black_square()],
    };
    let list = DisplayList { ops: vec![group] };
    let frame = gpu.render(&list, 10, 10, Affine::IDENTITY);
    let centre = |x: usize, y: usize| {
        let offset = (y * 10 + x) * 4;
        frame.rgba[offset]
    };
    let inside = centre(5, 5);
    let outside = centre(0, 0);
    eprintln!("group: inside {inside} outside {outside}");
    assert_eq!(outside, 255, "paper stays white outside the group");
    assert!(
        (120..=136).contains(&inside),
        "50% black over white should be ~127, got {inside}"
    );
}

#[test]
fn group_without_opacity_is_opaque() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the group test");
        return;
    };
    let group = DrawOp::Group {
        alpha: 1.0,
        blend: BlendMode::Normal,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![black_square()],
    };
    let frame = gpu.render(&DisplayList { ops: vec![group] }, 10, 10, Affine::IDENTITY);
    assert_eq!(frame.rgba[(5 * 10 + 5) * 4], 0);
}

#[test]
fn clip_op_scissors_to_its_bbox() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the clip test");
        return;
    };
    let clip = DrawOp::Clip {
        bbox: rect(2_000_000, 2_000_000, 6_000_000, 6_000_000),
        segments: rect_path(2.0, 2.0, 6.0, 6.0).into(),
        even_odd: false,
        stroke: None,
        ops: vec![black_square()],
    };
    let frame = gpu.render(&DisplayList { ops: vec![clip] }, 10, 10, Affine::IDENTITY);
    let at = |x: usize, y: usize| frame.rgba[(y * 10 + x) * 4];
    assert_eq!(at(3, 3), 0, "inside the clip stays black");
    assert_eq!(at(7, 7), 255, "the square outside the clip is cut");
    assert_eq!(at(1, 1), 255, "left of the clip stays white");
}

fn white_rect(left: f32, bottom: f32, right: f32, top: f32, alpha: f32) -> DrawOp {
    DrawOp::Path {
        segments: rect_path(left, bottom, right, top),
        bbox: rect(
            (left * 1.0e6) as i64,
            (bottom * 1.0e6) as i64,
            (right * 1.0e6) as i64,
            (top * 1.0e6) as i64,
        ),
        fill: Some([1.0, 1.0, 1.0, alpha]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    }
}

#[test]
fn luminance_soft_mask_limits_content_to_the_mask() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the soft-mask test");
        return;
    };
    let soft = DrawOp::SoftMask {
        mask: std::sync::Arc::new(DisplayList {
            ops: vec![white_rect(0.0, 0.0, 5.0, 10.0, 1.0)],
        }),
        luminance: true,
        blend: BlendMode::Normal,
        transfer: None,
        backdrop: None,
        ops: vec![black_square_expanded()],
    };
    let frame = gpu.render(&DisplayList { ops: vec![soft] }, 10, 10, Affine::IDENTITY);
    let at = |x: usize, y: usize| frame.rgba[(y * 10 + x) * 4];
    assert_eq!(at(2, 5), 0, "inside the mask stays black");
    assert_eq!(at(8, 5), 255, "outside the mask is white");
}

#[test]
fn alpha_soft_mask_scales_coverage() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the soft-mask test");
        return;
    };
    let soft = DrawOp::SoftMask {
        mask: std::sync::Arc::new(DisplayList {
            ops: vec![white_rect(0.0, 0.0, 10.0, 10.0, 0.5)],
        }),
        luminance: false,
        blend: BlendMode::Normal,
        transfer: None,
        backdrop: None,
        ops: vec![black_square_expanded()],
    };
    let frame = gpu.render(&DisplayList { ops: vec![soft] }, 10, 10, Affine::IDENTITY);
    let value = frame.rgba[(5 * 10 + 5) * 4];
    assert!(
        (126..=129).contains(&value),
        "50% alpha mask should halve the black, got {value}"
    );
}

fn black_square_expanded() -> DrawOp {
    DrawOp::Path {
        segments: rect_path(0.0, 0.0, 10.0, 10.0),
        bbox: rect(0, 0, 10_000_000, 10_000_000),
        fill: Some([0.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    }
}

#[test]
fn dashed_stroke_leaves_gaps() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the dash test");
        return;
    };
    use torcular_display::{PathSegment, StrokeCap, StrokeJoin, StrokeStyle};
    let p = |x: f32, y: f32| Point {
        x: (x * 1.0e6) as i64,
        y: (y * 1.0e6) as i64,
    };
    let dash = DrawOp::Path {
        segments: vec![
            PathSegment::MoveTo(p(0.0, 5.5)),
            PathSegment::LineTo(p(10.0, 5.5)),
        ],
        bbox: rect(0, 5_000_000, 10_000_000, 6_000_000),
        fill: None,
        stroke: Some(Box::new([0.0, 0.0, 0.0, 1.0])),
        width: 1.0,
        stroke_style: Some(std::sync::Arc::new(StrokeStyle {
            cap: StrokeCap::Butt,
            join: StrokeJoin::Miter,
            miter_limit: 10.0,
            dash: vec![2.0, 2.0],
            dash_offset: 0.0,
            residual: None,
        })),
        even_odd: false,
        glyph: None,
        rect_aa: false,
        blend: BlendMode::Normal,
    };
    let frame = gpu.render(&DisplayList { ops: vec![dash] }, 10, 10, Affine::IDENTITY);
    let ink_columns = (0..10)
        .filter(|x| frame.rgba[(5 * 10 + x) * 4] < 128)
        .count();
    eprintln!("dash: {ink_columns}/10 columns inked");
    assert!(
        (3..=7).contains(&ink_columns),
        "a 2-on/2-off dash should ink about half the line, got {ink_columns}"
    );
}

#[test]
fn knockout_group_replaces_instead_of_accumulating() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the knockout test");
        return;
    };
    use torcular_display::{PathSegment, StrokeCap, StrokeJoin, StrokeStyle};
    let _ = (
        StrokeCap::Butt,
        StrokeJoin::Miter,
        StrokeStyle::default(),
        std::marker::PhantomData::<PathSegment>,
    );
    let red = DrawOp::Path {
        segments: rect_path(0.0, 0.0, 6.0, 10.0),
        bbox: rect(0, 0, 6_000_000, 10_000_000),
        fill: Some([1.0, 0.0, 0.0, 0.5]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    };
    let blue = DrawOp::Path {
        segments: rect_path(4.0, 0.0, 10.0, 10.0),
        bbox: rect(4_000_000, 0, 10_000_000, 10_000_000),
        fill: Some([0.0, 0.0, 1.0, 0.5]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    };
    let group = DrawOp::Group {
        alpha: 1.0,
        blend: BlendMode::Normal,
        isolated: true,
        knockout: true,
        gray: false,
        ops: vec![red, blue],
    };
    let frame = gpu.render(&DisplayList { ops: vec![group] }, 10, 10, Affine::IDENTITY);
    let at = |x: usize, y: usize| {
        let offset = (y * 10 + x) * 4;
        (
            frame.rgba[offset],
            frame.rgba[offset + 1],
            frame.rgba[offset + 2],
        )
    };
    let red_only = at(2, 5);
    let overlap = at(5, 5);
    let blue_only = at(9, 5);
    eprintln!("knockout: red {red_only:?} overlap {overlap:?} blue {blue_only:?}");
    // Each child composites over the group's initial backdrop and replaces the
    // previous one by its coverage, so the 50% blue lands on the group buffer
    // (not on the red sibling's accumulated colour).
    assert!(
        (red_only.0 as i32 - 255).abs() < 6 && (red_only.1 as i32 - 127).abs() < 8,
        "red half over white"
    );
    assert!(
        (overlap.0 as i32 - 127).abs() < 8
            && (overlap.1 as i32 - 64).abs() < 8
            && (overlap.2 as i32 - 191).abs() < 8,
        "knockout overlap is blue over the initial backdrop"
    );
    assert!(
        (blue_only.0 as i32 - 127).abs() < 6 && blue_only.2 > 240,
        "blue half over white"
    );
}

#[test]
fn blend_group_multiplies_with_the_backdrop() {
    let Some(gpu) = torcular_gpu::GpuRenderer::new() else {
        eprintln!("no wgpu adapter available; skipping the blend-group test");
        return;
    };
    let red_page = DrawOp::Path {
        segments: rect_path(0.0, 0.0, 10.0, 10.0),
        bbox: rect(0, 0, 10_000_000, 10_000_000),
        fill: Some([1.0, 0.0, 0.0, 1.0]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    };
    let blue_half = DrawOp::Path {
        segments: rect_path(0.0, 0.0, 5.0, 10.0),
        bbox: rect(0, 0, 5_000_000, 10_000_000),
        fill: Some([0.0, 0.0, 1.0, 1.0]),
        stroke: None,
        width: 0.0,
        stroke_style: None,
        even_odd: false,
        glyph: None,
        rect_aa: true,
        blend: BlendMode::Normal,
    };
    let group = DrawOp::Group {
        alpha: 1.0,
        blend: BlendMode::Multiply,
        isolated: true,
        knockout: false,
        gray: false,
        ops: vec![blue_half],
    };
    let frame = gpu.render(
        &DisplayList {
            ops: vec![red_page, group],
        },
        10,
        10,
        Affine::IDENTITY,
    );
    let at = |x: usize, y: usize| {
        let offset = (y * 10 + x) * 4;
        (
            frame.rgba[offset],
            frame.rgba[offset + 1],
            frame.rgba[offset + 2],
        )
    };
    let multiplied = at(2, 5);
    let untouched = at(8, 5);
    eprintln!("blend group: multiplied {multiplied:?} untouched {untouched:?}");
    assert!(
        multiplied.0 < 8 && multiplied.1 < 8 && multiplied.2 < 8,
        "red x blue is black"
    );
    assert!(
        untouched.0 > 240 && untouched.1 < 8,
        "outside the group stays red"
    );
}
