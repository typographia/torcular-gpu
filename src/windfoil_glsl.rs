//! GLSL ES 3.00 port of the windfoil WGSL shader for WebGL2.
//!
//! The table layouts, uniforms, coverage math, guard profile, band integration
//! and even-odd winding match `windfoil.rs`; the WebGL2 example in
//! `crates/torcular-web/examples/windfoil-webgl2.js` embeds the same sources.

pub const WINDIFOIL_VERTEX_SHADER: &str = r#"#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec4 a_bbox;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec4 a_band;
layout(location = 3) in vec4 a_flags;

uniform vec2 u_res;

const float KERNEL_SKIRT_PX = 0.625;

flat out vec4 v_bbox;
flat out vec4 v_color;
flat out vec4 v_band;
flat out float v_fill_rule;

void main() {
    int vi = gl_VertexID;
    vec2 uv = vec2(float(vi & 1), float(vi >> 1));
    vec2 em = mix(
        a_bbox.xy - vec2(KERNEL_SKIRT_PX),
        a_bbox.zw + vec2(KERNEL_SKIRT_PX),
        uv
    );
    vec2 ndc = em / u_res * 2.0 - 1.0;
    gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
    v_bbox = a_bbox;
    v_color = a_color;
    v_band = a_band;
    v_fill_rule = a_flags.x;
}
"#;

pub const WINDIFOIL_FRAGMENT_SHADER: &str = r#"#version 300 es
precision highp float;
precision highp int;

uniform vec2 u_res;
uniform uint u_curves_w;
uniform uint u_rows_w;
uniform highp sampler2D u_curves;
uniform highp usampler2D u_rows;

const uint SORT_MIN = 4u;
const float GUARD_PX = 3.7;

flat in vec4 v_bbox;
flat in vec4 v_color;
flat in vec4 v_band;
flat in float v_fill_rule;

layout(location = 0) out vec4 o_color;

vec4 wselect(vec4 a, vec4 b, bvec4 cond) {
    return vec4(
        cond.x ? b.x : a.x,
        cond.y ? b.y : a.y,
        cond.z ? b.z : a.z,
        cond.w ? b.w : a.w
    );
}

vec4 load_curve_texel(uint index) {
    uint x = index % u_curves_w;
    uint y = index / u_curves_w;
    return texelFetch(u_curves, ivec2(int(x), int(y)), 0);
}

uvec4 load_row_texel(uint index) {
    uint x = index % u_rows_w;
    uint y = index / u_rows_w;
    return texelFetch(u_rows, ivec2(int(x), int(y)), 0);
}

float tri_wave(float t) {
    return 1.0 - abs(1.0 - (t - 2.0 * floor(t * 0.5)));
}

vec4 shade(vec4 color, float cov) {
    float a = color.a * cov;
    return vec4(color.rgb * a, a);
}

vec4 fold_shade(float f, float fill_rule, vec4 color) {
    float cov = fill_rule > 0.5 ? tri_wave(f) : min(abs(f), 1.0);
    return shade(color, cov);
}

float integrate_inside(vec2 a2, vec2 a1, float x0, float ta, float tb, float hx) {
    if (tb <= ta) {
        return 0.0;
    }
    float tm = 0.5 * (ta + tb);
    float d = 0.5 * (tb - ta);
    float x_mid = (a2.x * tm + a1.x) * tm + x0 + hx;
    vec2 dmid = 2.0 * a2 * tm + a1;
    return 2.0 * d * x_mid * dmid.y
        + (2.0 * d * d * d / 3.0) * (a2.x * dmid.y + 2.0 * a2.y * dmid.x);
}

float integrate_piece(vec2 q1, vec2 q2, vec2 q3, float lo, float hi, float hx) {
    vec2 a2 = q1 - 2.0 * q2 + q3;
    vec2 a1 = 2.0 * (q2 - q1);
    bool y_rising = q3.y >= q1.y;
    bool x_rising = q3.x >= q1.x;
    vec4 A2 = a2.yyxx;
    vec4 A1 = a1.yyxx;
    vec4 V = vec4(y_rising ? lo : hi, y_rising ? hi : lo, -hx, hx);
    bvec4 R = bvec4(y_rising, y_rising, x_rising, x_rising);
    vec4 SG = wselect(vec4(-1.0), vec4(1.0), R);
    vec4 C = q1.yyxx - V;
    bvec4 sat0 = greaterThanEqual(C * SG, vec4(0.0));
    bvec4 sat1 = lessThanEqual((q3.yyxx - V) * SG, vec4(0.0));
    vec4 disc = max(A1 * A1 - 4.0 * A2 * C, vec4(0.0));
    vec4 sq = sqrt(disc);
    vec4 qq = -0.5 * (A1 + wselect(-sq, sq, greaterThanEqual(A1, vec4(0.0))));
    bvec4 use_r1 = equal(lessThan(A1, vec4(0.0)), R);
    vec4 num = wselect(C, qq, use_r1);
    vec4 den = wselect(qq, A2, use_r1);
    bvec4 valid = notEqual(den, vec4(0.0));
    vec4 den_safe = wselect(vec4(1.0), den, valid);
    vec4 t_raw = clamp(
        wselect(vec4(0.0), num / den_safe, valid),
        vec4(0.0),
        vec4(1.0)
    );
    vec4 T = wselect(wselect(t_raw, vec4(1.0), sat1), vec4(0.0), sat0);
    if (T.y <= T.x) {
        return 0.0;
    }
    vec2 tc = clamp(T.zw, T.xx, T.yy);
    float t1 = x_rising ? tc.x : tc.y;
    float t2 = max(x_rising ? tc.y : tc.x, t1);
    float acc = integrate_inside(a2, a1, q1.x, t1, t2, hx);
    vec2 rab = x_rising ? vec2(t2, T.y) : vec2(T.x, t1);
    float d = max(rab.y - rab.x, 0.0);
    float tm = 0.5 * (rab.x + rab.y);
    acc = acc + d * (2.0 * a2.y * tm + a1.y) * (2.0 * hx);
    return acc;
}

float clipped_dy(float y1, float y3, float wlo, float whi) {
    return clamp(y3, wlo, whi) - clamp(y1, wlo, whi);
}

float integrate_band(uint start, uint count, vec2 rc, float wlo, float whi, float sx) {
    float acc = 0.0;
    float hx = sx * 0.5;
    bool sorted = count > SORT_MIN;
    float coord_ulp = max(abs(rc.x), abs(rc.y)) * 1.2e-7;
    for (uint i = 0u; i < count; i = i + 1u) {
        uint piece = start + i;
        vec4 t0 = load_curve_texel(piece * 2u);
        vec4 t1 = load_curve_texel(piece * 2u + 1u);
        vec2 q1 = t0.xy - rc;
        vec2 q3 = t1.xy - rc;
        float x_hull_max = max(q1.x, q3.x);
        if (x_hull_max <= -hx) {
            if (sorted) {
                break;
            }
            continue;
        }
        float py_lo = min(q1.y, q3.y);
        float py_hi = max(q1.y, q3.y);
        float lo = max(wlo, py_lo);
        float hi = min(whi, py_hi);
        if (hi <= lo) {
            continue;
        }
        float x_hull_min = min(q1.x, q3.x);
        if (x_hull_min >= hx) {
            acc = acc + sx * clipped_dy(q1.y, q3.y, wlo, whi);
            continue;
        }
        if (x_hull_max - x_hull_min + (py_hi - py_lo) <= coord_ulp * 16.0) {
            float xm = clamp((q1.x + q3.x) * 0.5, -hx, hx) + hx;
            acc = acc + xm * clipped_dy(q1.y, q3.y, wlo, whi);
            continue;
        }
        vec2 q2 = t0.zw - rc;
        acc = acc + integrate_piece(q1, q2, q3, lo, hi, hx);
    }
    return acc;
}

uint band_index(float dy, float invH, uint R) {
    return uint(clamp(floor(dy * invH), 0.0, float(R) - 1.0));
}

vec2 band_edges(float base, uint ri, float bandH) {
    return base + vec2(float(ri), float(ri) + 1.0) * bandH;
}

float overlap1d(float a0, float a1, float b0, float b1) {
    return max(min(a1, b1) - max(a0, b0), 0.0);
}

float integrate_face(vec4 band, float y0, vec2 rc, vec2 s) {
    uint rowBase = uint(band.x);
    uint R = uint(band.y);
    float bandH = band.z;
    float invH = band.w;
    float sy2 = s.y * 0.5;
    float dy0 = y0 - rc.y;
    uint ri0 = band_index(-dy0 - sy2, invH, R);
    uint ri1 = band_index(-dy0 + sy2, invH, R);
    float f_int = 0.0;
    for (uint ri = ri0; ri <= ri1; ri = ri + 1u) {
        float w_lo = -sy2;
        float w_hi = sy2;
        if (R > 1u) {
            vec2 e = band_edges(dy0, ri, bandH);
            w_lo = max(w_lo, e.x);
            w_hi = min(w_hi, e.y);
        }
        if (w_hi <= w_lo) {
            continue;
        }
        uvec4 row = load_row_texel((rowBase + ri) * 2u);
        f_int = f_int + integrate_band(row.x, row.y, rc, w_lo, w_hi, s.x);
    }
    return f_int;
}

float profile_face(vec4 band, vec4 bbox, vec2 rc, vec2 s) {
    vec2 pixLo = rc - s * 0.5;
    vec2 pixHi = rc + s * 0.5;
    if (overlap1d(pixLo.x, pixHi.x, bbox.x, bbox.z) <= 0.0) {
        return 0.0;
    }
    uint rowBase = uint(band.x);
    uint R = uint(band.y);
    float bandH = band.z;
    float invH = band.w;
    float y0 = bbox.y;
    uint ri0 = band_index(pixLo.y - y0, invH, R);
    uint ri1 = band_index(pixHi.y - y0, invH, R);
    float ink = 0.0;
    for (uint ri = ri0; ri <= ri1; ri = ri + 1u) {
        uvec4 t0 = load_row_texel((rowBase + ri) * 2u);
        uvec4 t1 = load_row_texel((rowBase + ri) * 2u + 1u);
        vec2 e = band_edges(y0, ri, bandH);
        float oy = overlap1d(pixLo.y, pixHi.y, e.x, e.y);
        float ox = overlap1d(
            pixLo.x,
            pixHi.x,
            uintBitsToFloat(t0.w),
            uintBitsToFloat(t1.x)
        );
        ink = ink + uintBitsToFloat(t0.z) * oy * ox;
    }
    return ink;
}

void main() {
    vec2 rc = vec2(gl_FragCoord.x, u_res.y - gl_FragCoord.y);
    vec2 s = max(fwidth(rc), vec2(1e-9));
    float f;
    if (all(greaterThanEqual(s * GUARD_PX, v_bbox.zw - v_bbox.xy))) {
        f = profile_face(v_band, v_bbox, rc, s) / (s.x * s.y);
    } else {
        f = integrate_face(v_band, v_bbox.y, rc, s) / (s.x * s.y);
    }
    o_color = fold_shade(f, v_fill_rule, v_color);
}
"#;

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::{WINDIFOIL_FRAGMENT_SHADER, WINDIFOIL_VERTEX_SHADER};

    #[test]
    fn glsl_es_300_shaders_compile_when_validator_is_available() {
        let probe = Command::new("glslangValidator").arg("--version").output();
        if probe.is_err() {
            eprintln!("glslangValidator unavailable; skipping GLSL compile check");
            return;
        }
        let dir = std::env::temp_dir();
        let stamp = std::process::id();
        let vert = dir.join(format!("torcular-windfoil-{stamp}.vert"));
        let frag = dir.join(format!("torcular-windfoil-{stamp}.frag"));
        std::fs::write(&vert, WINDIFOIL_VERTEX_SHADER).unwrap();
        std::fs::write(&frag, WINDIFOIL_FRAGMENT_SHADER).unwrap();
        for (stage, path) in [("vert", &vert), ("frag", &frag)] {
            let output = Command::new("glslangValidator")
                .arg("-S")
                .arg(stage)
                .arg(path)
                .output()
                .unwrap();
            if !output.status.success() {
                panic!(
                    "{stage} shader failed to compile:\n{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
        let _ = std::fs::remove_file(vert);
        let _ = std::fs::remove_file(frag);
    }

    #[test]
    fn webgl2_example_embeds_the_same_shader_sources() {
        let example = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../torcular-web/examples/windfoil-webgl2.js"
        );
        let Ok(js) = std::fs::read_to_string(example) else {
            eprintln!("windfoil-webgl2.js example unavailable; skipping source sync check");
            return;
        };
        assert!(
            js.contains(WINDIFOIL_VERTEX_SHADER),
            "windfoil-webgl2.js vertex shader drifted from torcular-gpu"
        );
        assert!(
            js.contains(WINDIFOIL_FRAGMENT_SHADER),
            "windfoil-webgl2.js fragment shader drifted from torcular-gpu"
        );
    }
}
