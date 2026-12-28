//! Shared DisplayList -> windfoil table conversion.
//!
//! This module is compiled into `torcular-gpu` (feature `windfoil`, for the
//! wgpu prototype) and included by `torcular-web` (for the wasm bridge to
//! `examples/windfoil-webgl2.js`).  Keeping the band builder here means the
//! GPU and WebGL2 paths consume byte-for-byte the same tables and warnings.
//!
//! Table layouts match `windfoil-webgl2.js`:
//! * curves: `RGBA32F`, `[q1.x, q1.y, q2.x, q2.y, q3.x, q3.y, 0, 0]` per piece
//! * rows: `RGBA32UI`, `[start, count, density_bits, bx_min_bits, bx_max_bits,
//!   0, 0, 0]` per band row
//! * instances: 16 floats, `bbox[4], color[4], band[4], flags[4]`

use std::cmp::Ordering;

use torcular_display::{Affine, BlendMode, DisplayList, DrawOp, PathSegment};
use torcular_layout::Point;

const BAND_SORT_MIN: usize = 4;
const TARGET_PER_BAND: usize = 10;
const MAX_BANDS: usize = 64;
/// Same cap as `WINDIFOIL_MAX_TEXTURE_SIDE` in `windfoil-webgl2.js`.
const MAX_TABLE_TEXEL_SIDE: usize = 4096;
const MAX_TABLE_TEXELS: usize = MAX_TABLE_TEXEL_SIDE * MAX_TABLE_TEXEL_SIDE;
const MAX_INSTANCES: usize = 65536;

/// Windfoil tables plus the display-list ops that need the CPU fallback.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindfoilScene {
    pub curves: Vec<f32>,
    pub rows: Vec<u32>,
    pub instances: Vec<f32>,
    pub warnings: Vec<String>,
}

impl WindfoilScene {
    pub fn instance_count(&self) -> usize {
        self.instances.len() / 16
    }

    pub fn is_supported(&self) -> bool {
        self.warnings.is_empty()
    }
}

/// Converts the supported top-level fill-only normal-blend paths and glyph
/// outlines in `list` into windfoil tables for `transform` (page -> device).
/// Unsupported ops are skipped and reported once each in `warnings`.
pub fn scene_from_display_list(list: &DisplayList, transform: Affine) -> WindfoilScene {
    let mut scene = WindfoilScene::default();
    for op in &list.ops {
        match op {
            DrawOp::Path {
                segments,
                fill: Some(fill),
                stroke: None,
                even_odd,
                blend,
                ..
            } if *blend == BlendMode::Normal => {
                push_shape(
                    path_pieces(segments, transform),
                    *fill,
                    *even_odd,
                    &mut scene,
                );
            }
            DrawOp::GlyphPath {
                outline,
                fill: Some(fill),
                blend,
                glyph,
                ..
            } if *blend == BlendMode::Normal => {
                let origin = glyph.origin;
                let segments: Vec<PathSegment> = outline
                    .segments
                    .iter()
                    .map(|segment| match segment {
                        PathSegment::MoveTo(p) => PathSegment::MoveTo(to_micro(p, origin)),
                        PathSegment::LineTo(p) => PathSegment::LineTo(to_micro(p, origin)),
                        PathSegment::CubicTo {
                            control1,
                            control2,
                            to,
                        } => PathSegment::CubicTo {
                            control1: to_micro(control1, origin),
                            control2: to_micro(control2, origin),
                            to: to_micro(to, origin),
                        },
                        PathSegment::Close => PathSegment::Close,
                    })
                    .collect();
                push_shape(
                    path_pieces(&segments, transform),
                    *fill,
                    false,
                    &mut scene,
                );
            }
            other => push_warning(&mut scene.warnings, unsupported_label(other)),
        }
    }
    scene
}

fn unsupported_label(op: &DrawOp) -> &'static str {
    match op {
        DrawOp::Path { .. } | DrawOp::GlyphPath { .. } => {
            "windfoil prototype: only normal-blend filled paths"
        }
        DrawOp::Glyph { .. } => "windfoil prototype: bitmap glyphs unsupported",
        DrawOp::Image { .. } => "windfoil prototype: images unsupported",
        DrawOp::Group { .. } => "windfoil prototype: groups unsupported",
        DrawOp::Clip { .. } => "windfoil prototype: clips unsupported",
        DrawOp::SoftMask { .. } => "windfoil prototype: soft masks unsupported",
        _ => "windfoil prototype: unsupported draw op",
    }
}

fn push_warning(warnings: &mut Vec<String>, label: &str) {
    if !warnings.iter().any(|existing| existing == label) {
        warnings.push(label.to_string());
    }
}

fn push_shape(
    pieces: Vec<[f32; 6]>,
    fill: [f32; 4],
    even_odd: bool,
    scene: &mut WindfoilScene,
) {
    if pieces.is_empty() {
        return;
    }
    if scene.instance_count() >= MAX_INSTANCES {
        push_warning(
            &mut scene.warnings,
            "windfoil prototype: instance limit exceeded",
        );
        return;
    }
    let curve_len = scene.curves.len();
    let row_len = scene.rows.len();
    let header = band_pieces(&pieces, &mut scene.curves, &mut scene.rows);
    if scene.curves.len() / 4 > MAX_TABLE_TEXELS || scene.rows.len() / 4 > MAX_TABLE_TEXELS {
        scene.curves.truncate(curve_len);
        scene.rows.truncate(row_len);
        push_warning(
            &mut scene.warnings,
            "windfoil prototype: table exceeds texture limits",
        );
        return;
    }
    let y0 = pieces
        .iter()
        .map(|p| p[1].min(p[3]).min(p[5]))
        .fold(f32::INFINITY, f32::min);
    let y1 = pieces
        .iter()
        .map(|p| p[1].max(p[3]).max(p[5]))
        .fold(f32::NEG_INFINITY, f32::max);
    let x0 = pieces
        .iter()
        .map(|p| p[0].min(p[2]).min(p[4]))
        .fold(f32::INFINITY, f32::min);
    let x1 = pieces
        .iter()
        .map(|p| p[0].max(p[2]).max(p[4]))
        .fold(f32::NEG_INFINITY, f32::max);
    if !(y1 > y0) || !(x1 > x0) {
        return;
    }
    scene.instances.extend_from_slice(&[
        x0,
        y0,
        x1,
        y1,
        fill[0],
        fill[1],
        fill[2],
        fill[3],
        header.row_base as f32,
        header.band_count as f32,
        header.band_h,
        header.inv_h,
        if even_odd { 1.0 } else { 0.0 },
        0.0,
        0.0,
        0.0,
    ]);
}

struct Header {
    row_base: u32,
    band_count: u32,
    band_h: f32,
    inv_h: f32,
}

fn to_micro(point: &torcular_display::ClipPoint, origin: Point) -> Point {
    Point {
        x: origin.x + (f64::from(point.x) * 1.0e6).round() as i64,
        y: origin.y + (f64::from(point.y) * 1.0e6).round() as i64,
    }
}

fn path_pieces(segments: &[PathSegment], transform: Affine) -> Vec<[f32; 6]> {
    let map_point = |p: Point| -> (f32, f32) {
        transform.map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6)
    };
    let mut pieces = Vec::new();
    let mut current: Option<(f32, f32)> = None;
    let mut start: Option<(f32, f32)> = None;
    let mut open = false;
    let close_contour = |current: &mut Option<(f32, f32)>,
                         start: Option<(f32, f32)>,
                         open: &mut bool,
                         pieces: &mut Vec<[f32; 6]>| {
        if *open {
            if let (Some(cur), Some(st)) = (*current, start) {
                let dx = cur.0 - st.0;
                let dy = cur.1 - st.1;
                if dx * dx + dy * dy > 1.0e-12 {
                    push_line(cur, st, pieces);
                }
                *current = Some(st);
            }
            *open = false;
        }
    };
    for segment in segments {
        match segment {
            PathSegment::MoveTo(p) => {
                close_contour(&mut current, start, &mut open, &mut pieces);
                let pt = map_point(*p);
                current = Some(pt);
                start = Some(pt);
                open = true;
            }
            PathSegment::LineTo(p) => {
                if let Some(cur) = current {
                    let pt = map_point(*p);
                    push_line(cur, pt, &mut pieces);
                    current = Some(pt);
                    if start.is_none() {
                        start = Some(cur);
                        open = true;
                    }
                }
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                if let Some(cur) = current {
                    let c1 = map_point(*control1);
                    let c2 = map_point(*control2);
                    let end = map_point(*to);
                    cubic_to_quads(cur, c1, c2, end, 3, &mut pieces);
                    current = Some(end);
                    if start.is_none() {
                        start = Some(cur);
                        open = true;
                    }
                }
            }
            PathSegment::Close => {
                close_contour(&mut current, start, &mut open, &mut pieces);
                current = None;
                start = None;
            }
        }
    }
    close_contour(&mut current, start, &mut open, &mut pieces);
    pieces
}

fn push_line(p0: (f32, f32), p1: (f32, f32), pieces: &mut Vec<[f32; 6]>) {
    let cx = (p0.0 + p1.0) * 0.5;
    let cy = (p0.1 + p1.1) * 0.5;
    push_monotone_pieces([p0.0, p0.1, cx, cy, p1.0, p1.1], pieces);
}

fn split_cubic(c: [[f32; 2]; 4], t: f32) -> ([[f32; 2]; 4], [[f32; 2]; 4]) {
    let lerp = |a: [f32; 2], b: [f32; 2]| -> [f32; 2] {
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    let p01 = lerp(c[0], c[1]);
    let p12 = lerp(c[1], c[2]);
    let p23 = lerp(c[2], c[3]);
    let p012 = lerp(p01, p12);
    let p123 = lerp(p12, p23);
    let mid = lerp(p012, p123);
    ([c[0], p01, p012, mid], [mid, p123, p23, c[3]])
}

fn cubic_to_quads(
    p0: (f32, f32),
    c1: (f32, f32),
    c2: (f32, f32),
    p3: (f32, f32),
    depth: u32,
    pieces: &mut Vec<[f32; 6]>,
) {
    let c = [[p0.0, p0.1], [c1.0, c1.1], [c2.0, c2.1], [p3.0, p3.1]];
    if depth == 0 {
        let qx = (3.0 * (c[1][0] + c[2][0]) - c[0][0] - c[3][0]) * 0.25;
        let qy = (3.0 * (c[1][1] + c[2][1]) - c[0][1] - c[3][1]) * 0.25;
        push_monotone_pieces([c[0][0], c[0][1], qx, qy, c[3][0], c[3][1]], pieces);
        return;
    }
    let (left, right) = split_cubic(c, 0.5);
    for half in [left, right] {
        cubic_to_quads(
            (half[0][0], half[0][1]),
            (half[1][0], half[1][1]),
            (half[2][0], half[2][1]),
            (half[3][0], half[3][1]),
            depth - 1,
            pieces,
        );
    }
}

fn extremum_t(p0: f32, p1: f32, p2: f32) -> Option<f32> {
    let a = p0 - 2.0 * p1 + p2;
    if a == 0.0 {
        return None;
    }
    let t = (p0 - p1) / a;
    (t > 0.0 && t < 1.0).then_some(t)
}

fn subdivide(q: [f32; 6], t: f32) -> ([f32; 6], [f32; 6]) {
    let lerp = |a: f32, b: f32| a + (b - a) * t;
    let x01 = lerp(q[0], q[2]);
    let y01 = lerp(q[1], q[3]);
    let x12 = lerp(q[2], q[4]);
    let y12 = lerp(q[3], q[5]);
    let xm = lerp(x01, x12);
    let ym = lerp(y01, y12);
    (
        [q[0], q[1], x01, y01, xm, ym],
        [xm, ym, x12, y12, q[4], q[5]],
    )
}

fn push_monotone_pieces(q: [f32; 6], out: &mut Vec<[f32; 6]>) {
    let tx = extremum_t(q[0], q[2], q[4]);
    let ty = extremum_t(q[1], q[3], q[5]);
    let (first, second) = match (tx, ty) {
        (Some(a), Some(b)) => (Some(a.min(b)), Some(a.max(b))),
        (Some(a), None) => (Some(a), None),
        (None, Some(b)) => (Some(b), None),
        (None, None) => (None, None),
    };
    let mut rest = q;
    let mut consumed = 0.0f32;
    for split in [first, second] {
        let Some(t) = split else { continue };
        let denom = 1.0 - consumed;
        let local = if denom > 0.0 {
            (t - consumed) / denom
        } else {
            1.0
        };
        if !(local > 0.0 && local < 1.0) {
            continue;
        }
        let (left, right) = subdivide(rest, local);
        out.push(left);
        rest = right;
        consumed = t;
    }
    out.push(rest);
}

fn choose_bands(piece_count: usize) -> usize {
    if piece_count <= TARGET_PER_BAND {
        return 1;
    }
    piece_count.div_ceil(TARGET_PER_BAND).min(MAX_BANDS)
}

fn band_index(y: f32, y0: f32, inv_h: f32, r: usize) -> usize {
    if inv_h <= 0.0 {
        return 0;
    }
    (((y - y0) * inv_h).floor() as i64).clamp(0, r as i64 - 1) as usize
}

fn mono_root_t(a: f64, b: f64, e0: f64, e1: f64, v: f64, rising: bool) -> f64 {
    if if rising { e0 >= v } else { e0 <= v } {
        return 0.0;
    }
    if if rising { e1 <= v } else { e1 >= v } {
        return 1.0;
    }
    let c = e0 - v;
    if a.abs() < 1.0e-12 * b.abs().max(1.0) {
        return (-c / b).clamp(0.0, 1.0);
    }
    let disc = (b * b - 4.0 * a * c).max(0.0);
    let mut sign = if b >= 0.0 { 1.0 } else { -1.0 };
    if b == 0.0 {
        sign = 1.0;
    }
    let q = -0.5 * (b + sign * disc.sqrt());
    let r1 = q / a;
    let r2 = if q != 0.0 { c / q } else { 0.0 };
    let want = if rising { 1.0 } else { -1.0 };
    let t = if (2.0 * a * r1 + b) * want >= 0.0 {
        r1
    } else {
        r2
    };
    t.clamp(0.0, 1.0)
}

fn band_winding_area(pieces: &[[f32; 6]], bucket: &[usize], x0: f64, b0: f64, b1: f64) -> f64 {
    let mut area = 0.0f64;
    for &k in bucket {
        let p = &pieces[k];
        let x0p = f64::from(p[0]);
        let y0p = f64::from(p[1]);
        let cx = f64::from(p[2]);
        let cy = f64::from(p[3]);
        let x1p = f64::from(p[4]);
        let y1p = f64::from(p[5]);
        let lo = b0.max(y0p.min(y1p));
        let hi = b1.min(y0p.max(y1p));
        if hi <= lo {
            continue;
        }
        let rising = y1p >= y0p;
        let ay = y0p - 2.0 * cy + y1p;
        let by = 2.0 * (cy - y0p);
        let ta = mono_root_t(ay, by, y0p, y1p, if rising { lo } else { hi }, rising);
        let tb = mono_root_t(ay, by, y0p, y1p, if rising { hi } else { lo }, rising);
        if tb <= ta {
            continue;
        }
        let ax = x0p - 2.0 * cx + x1p;
        let bx = 2.0 * (cx - x0p);
        let cx0 = x0p - x0;
        let c3 = 2.0 * ax * ay;
        let c2 = ax * by + 2.0 * bx * ay;
        let c1 = bx * by + 2.0 * cx0 * ay;
        let c0 = cx0 * by;
        let f = |t: f64| -> f64 { ((c3 / 4.0 * t + c2 / 3.0) * t + c1 / 2.0) * t * t + c0 * t };
        area += f(tb) - f(ta);
    }
    area
}

fn band_pieces(pieces: &[[f32; 6]], curve_out: &mut Vec<f32>, row_out: &mut Vec<u32>) -> Header {
    let n = pieces.len();
    let r = choose_bands(n);
    let y0 = pieces
        .iter()
        .map(|p| p[1].min(p[3]).min(p[5]))
        .fold(f32::INFINITY, f32::min);
    let y1 = pieces
        .iter()
        .map(|p| p[1].max(p[3]).max(p[5]))
        .fold(f32::NEG_INFINITY, f32::max);
    let inv_h = if r > 1 && y1 > y0 {
        r as f32 / (y1 - y0)
    } else {
        0.0
    };
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); r];
    let mut x_left = f64::INFINITY;
    for (k, p) in pieces.iter().enumerate() {
        let y_lo = p[1].min(p[3]).min(p[5]);
        let y_hi = p[1].max(p[3]).max(p[5]);
        let lo = band_index(y_lo, y0, inv_h, r);
        let hi = band_index(y_hi, y0, inv_h, r);
        for bucket in &mut buckets[lo..=hi] {
            bucket.push(k);
        }
        x_left = x_left
            .min(f64::from(p[0]))
            .min(f64::from(p[2]))
            .min(f64::from(p[4]));
    }
    let band_h = if r > 1 { (y1 - y0) / r as f32 } else { y1 - y0 };
    let header_band_h = if r > 1 { 1.0 / inv_h } else { band_h };
    let row_base = (row_out.len() / 8) as u32;
    let x_max = |p: &[f32; 6]| p[0].max(p[2]).max(p[4]);
    let x_min = |p: &[f32; 6]| p[0].min(p[2]).min(p[4]);
    let has_y_span = |p: &[f32; 6]| p[1] != p[3] || p[1] != p[5];
    for (b, bucket) in buckets.iter_mut().enumerate() {
        if bucket.len() > BAND_SORT_MIN {
            bucket.sort_by(|a, c| {
                x_max(&pieces[*c])
                    .partial_cmp(&x_max(&pieces[*a]))
                    .unwrap_or(Ordering::Equal)
            });
        }
        let start = (curve_out.len() / 8) as u32;
        let mut count = 0u32;
        for &k in bucket.iter() {
            let p = &pieces[k];
            if has_y_span(p) {
                curve_out.extend_from_slice(&[p[0], p[1], p[2], p[3], p[4], p[5], 0.0, 0.0]);
                count += 1;
            }
        }
        let mut bx_min = 3.0e38f32;
        let mut bx_max = -3.0e38f32;
        for &k in bucket.iter() {
            let p = &pieces[k];
            bx_min = bx_min.min(x_min(p));
            bx_max = bx_max.max(x_max(p));
        }
        let area = band_winding_area(
            pieces,
            bucket,
            x_left,
            f64::from(y0) + b as f64 * f64::from(band_h),
            f64::from(y0) + (b + 1) as f64 * f64::from(band_h),
        );
        let density = area / (f64::from(header_band_h) * f64::from(bx_max - bx_min)).max(1.0e-30);
        row_out.extend_from_slice(&[
            start,
            count,
            (density as f32).to_bits(),
            bx_min.to_bits(),
            bx_max.to_bits(),
            0,
            0,
            0,
        ]);
    }
    Header {
        row_base,
        band_count: r as u32,
        band_h: header_band_h,
        inv_h,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use torcular_display::{
        ClipPath, GlyphOutline, GlyphSnap, ImageColorSpace, ImageData, ImageFilter,
    };
    use torcular_layout::Rect;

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

    fn fill(
        segments: Vec<PathSegment>,
        colour: [f32; 4],
        even_odd: bool,
        blend: BlendMode,
    ) -> DrawOp {
        DrawOp::Path {
            segments,
            bbox: Rect {
                left: 0,
                bottom: 0,
                right: 10_000_000,
                top: 10_000_000,
            },
            fill: Some(colour),
            stroke: None,
            width: 0.0,
            stroke_style: None,
            even_odd,
            glyph: None,
            rect_aa: true,
            blend,
        }
    }

    #[test]
    fn rect_scene_has_one_instance_and_tables() {
        let list = DisplayList {
            ops: vec![fill(
                rect_path(8.0, 8.0, 88.0, 40.0),
                [0.0, 0.0, 0.0, 1.0],
                false,
                BlendMode::Normal,
            )],
        };
        let scene = scene_from_display_list(&list, Affine::IDENTITY);
        assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
        assert_eq!(scene.instance_count(), 1);
        assert_eq!(scene.instances.len(), 16);
        assert!(!scene.curves.is_empty());
        assert!(scene.curves.len() % 8 == 0);
        assert!(scene.rows.len() % 8 == 0);
        let bbox = &scene.instances[0..4];
        assert_eq!(bbox, [8.0, 8.0, 88.0, 40.0]);
        assert_eq!(&scene.instances[4..8], &[0.0, 0.0, 0.0, 1.0]);
        assert_eq!(scene.instances[12], 0.0, "nonzero fill rule flag");
    }

    #[test]
    fn cubic_path_gets_multiple_pieces_and_even_odd_flag() {
        let mut ring = circle_path(48.0, 48.0, 34.0);
        ring.extend(circle_path(48.0, 48.0, 16.0));
        let list = DisplayList {
            ops: vec![fill(
                ring,
                [0.0, 0.25, 0.5, 1.0],
                true,
                BlendMode::Normal,
            )],
        };
        let scene = scene_from_display_list(&list, Affine::IDENTITY);
        assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
        assert_eq!(scene.instance_count(), 1);
        assert!(scene.curves.len() >= 8 * 8, "curves have several pieces");
        assert!(scene.rows.len() >= 16, "bands have at least two rows");
        assert_eq!(scene.instances[12], 1.0, "even-odd fill rule flag");
    }

    #[test]
    fn glyph_path_is_translated_by_origin_and_transform() {
        let clip = |x: f32, y: f32| torcular_display::ClipPoint { x, y };
        let outline = Arc::new(GlyphOutline {
            segments: vec![
                PathSegment::MoveTo(clip(0.0, 0.0)),
                PathSegment::LineTo(clip(4.0, 0.0)),
                PathSegment::LineTo(clip(4.0, 6.0)),
                PathSegment::LineTo(clip(0.0, 6.0)),
                PathSegment::Close,
            ],
            shape: 7,
        });
        let list = DisplayList {
            ops: vec![DrawOp::GlyphPath {
                outline,
                bbox: Rect {
                    left: 10_000_000,
                    bottom: 20_000_000,
                    right: 14_000_000,
                    top: 26_000_000,
                },
                fill: Some([0.1, 0.2, 0.3, 1.0]),
                blend: BlendMode::Normal,
                glyph: GlyphSnap {
                    origin: p(10.0, 20.0),
                    advance: p(5.0, 0.0),
                    run: 0,
                    size: 12.0,
                    shape: 7,
                },
            }],
        };
        let transform = Affine::from_row(2.0, 0.0, 0.0, 2.0, 5.0, 7.0);
        let scene = scene_from_display_list(&list, transform);
        assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
        assert_eq!(scene.instance_count(), 1);
        let bbox = &scene.instances[0..4];
        assert_eq!(bbox, [25.0, 47.0, 33.0, 59.0]);
    }

    #[test]
    fn unsupported_ops_warn_once_and_are_skipped() {
        let image = Arc::new(ImageData {
            lab: false,
            width: 1,
            height: 1,
            bits_per_component: 8,
            color_space: ImageColorSpace::Rgb,
            filter: ImageFilter::Raw,
            data: Arc::new(vec![0, 0, 0, 255]),
            palette: None,
            cmyk_palette: None,
            cmyk_palette_icc: None,
            palette_icc: None,
            palette_src: None,
            mask_ranges: None,
            decode: None,
            image_mask: false,
            smask: None,
            mask_image: None,
            matte: None,
            icc: None,
            interpolate: false,
        });
        let list = DisplayList {
            ops: vec![
                fill(
                    rect_path(0.0, 0.0, 10.0, 10.0),
                    [0.0, 0.0, 0.0, 1.0],
                    false,
                    BlendMode::Multiply,
                ),
                fill(
                    rect_path(0.0, 0.0, 10.0, 10.0),
                    [0.0, 0.0, 0.0, 1.0],
                    false,
                    BlendMode::Normal,
                ),
                DrawOp::Glyph {
                    face: Arc::new(Vec::new()),
                    face_index: 0,
                    gid: 1,
                    hinted: false,
                    mm_weight: 0,
                    mm_width: 0.0,
                    linear: [1.0, 0.0, 0.0, 1.0],
                    origin: p(2.0, 3.0),
                    fill: [0.0, 0.0, 0.0, 1.0],
                    bbox: Rect::ZERO,
                    blend: BlendMode::Normal,
                },
                DrawOp::Image {
                    bbox: Rect::ZERO,
                    image,
                    matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    tint: None,
                    ink: None,
                    intent: 0,
                    bpc: None,
                    alpha: 1.0,
                    blend: BlendMode::Normal,
                },
                DrawOp::Group {
                    alpha: 1.0,
                    blend: BlendMode::Normal,
                    isolated: false,
                    knockout: false,
                    gray: false,
                    ops: Vec::new(),
                },
                DrawOp::Clip {
                    bbox: Rect::ZERO,
                    segments: ClipPath::default(),
                    even_odd: false,
                    stroke: None,
                    ops: Vec::new(),
                },
                DrawOp::Clip {
                    bbox: Rect::ZERO,
                    segments: ClipPath::default(),
                    even_odd: false,
                    stroke: None,
                    ops: Vec::new(),
                },
                fill(
                    rect_path(0.0, 0.0, 10.0, 10.0),
                    [0.0, 0.0, 0.0, 1.0],
                    false,
                    BlendMode::Normal,
                ),
            ],
        };
        let scene = scene_from_display_list(&list, Affine::IDENTITY);
        assert_eq!(
            scene.warnings,
            vec![
                "windfoil prototype: only normal-blend filled paths".to_string(),
                "windfoil prototype: bitmap glyphs unsupported".to_string(),
                "windfoil prototype: images unsupported".to_string(),
                "windfoil prototype: groups unsupported".to_string(),
                "windfoil prototype: clips unsupported".to_string(),
            ]
        );
        assert_eq!(scene.instance_count(), 2, "supported rects still convert");
        assert!(!scene.is_supported());
    }

    #[test]
    fn empty_and_degenerate_scene_has_no_instances() {
        let empty = scene_from_display_list(&DisplayList::default(), Affine::IDENTITY);
        assert!(empty.warnings.is_empty());
        assert_eq!(empty.instance_count(), 0);
        let mut flat = rect_path(0.0, 5.0, 10.0, 5.0);
        flat.truncate(4);
        let list = DisplayList {
            ops: vec![fill(
                flat,
                [0.0, 0.0, 0.0, 1.0],
                false,
                BlendMode::Normal,
            )],
        };
        let scene = scene_from_display_list(&list, Affine::IDENTITY);
        assert!(scene.warnings.is_empty());
        assert_eq!(scene.instance_count(), 0);
    }
}
