//! Windfoil-style analytic coverage prototype (feature `windfoil`).
//!
//! Port of the box-filter winding integral and row-band gather from
//! windfoil-algorithm (Apache-2.0) as a fill-only GPU pipeline.  Curve and row
//! tables live in RGBA32F/RGBA32Uint textures and instances arrive as vertex
//! attributes, so the shader needs neither storage buffers nor compute and
//! stays within Firefox's WebGPU default limits (2D texture <= 8192).

use std::cmp::Ordering;

use bytemuck::{Pod, Zeroable};
use torcular_display::{Affine, DisplayList, DrawOp, PathSegment};

use crate::GpuFrame;

const BAND_SORT_MIN: usize = 4;
const TARGET_PER_BAND: usize = 10;
const MAX_BANDS: usize = 64;
const MAX_TEXTURE_SIDE: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniforms {
    res: [f32; 2],
    curves_w: u32,
    rows_w: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Instance {
    bbox: [f32; 4],
    color: [f32; 4],
    band: [f32; 4],
    flags: [f32; 4],
}

struct Header {
    row_base: u32,
    band_count: u32,
    band_h: f32,
    inv_h: f32,
}

pub struct WindfoilRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_layout: wgpu::BindGroupLayout,
}

impl WindfoilRenderer {
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let limits = wgpu::Limits::default();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("torcular-gpu-windfoil"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("torcular-gpu-windfoil-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("torcular-gpu-windfoil-bind-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-windfoil-layout"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("torcular-gpu-windfoil-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Instance>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 16,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 32,
                            shader_location: 2,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 48,
                            shader_location: 3,
                        },
                    ],
                }],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        Some(Self {
            device,
            queue,
            pipeline,
            bind_layout,
        })
    }

    /// Rasterises top-level fill-only paths / glyph outlines on the GPU.
    /// Other display ops are reported in `warnings` and skipped.
    pub fn render(
        &self,
        list: &DisplayList,
        width: u32,
        height: u32,
        transform: Affine,
    ) -> GpuFrame {
        let mut warnings = Vec::new();
        let mut curves: Vec<f32> = Vec::new();
        let mut rows: Vec<u32> = Vec::new();
        let mut instances: Vec<Instance> = Vec::new();
        if width == 0 || height == 0 {
            return GpuFrame {
                width,
                height,
                rgba: Vec::new(),
                warnings,
            };
        }
        for op in &list.ops {
            match op {
                DrawOp::Path {
                    segments,
                    fill: Some(fill),
                    stroke: None,
                    even_odd,
                    blend,
                    ..
                } if *blend == torcular_display::BlendMode::Normal => {
                    self.push_shape(
                        path_pieces(segments, transform),
                        *fill,
                        *even_odd,
                        &mut curves,
                        &mut rows,
                        &mut instances,
                    );
                }
                DrawOp::GlyphPath {
                    outline,
                    fill: Some(fill),
                    blend,
                    glyph,
                    ..
                } if *blend == torcular_display::BlendMode::Normal => {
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
                    self.push_shape(
                        path_pieces(&segments, transform),
                        *fill,
                        false,
                        &mut curves,
                        &mut rows,
                        &mut instances,
                    );
                }
                other => {
                    let label = match other {
                        DrawOp::Path { .. } | DrawOp::GlyphPath { .. } => {
                            "windfoil prototype: only normal-blend filled paths"
                        }
                        DrawOp::Glyph { .. } => "windfoil prototype: bitmap glyphs unsupported",
                        DrawOp::Image { .. } => "windfoil prototype: images unsupported",
                        DrawOp::Group { .. } => "windfoil prototype: groups unsupported",
                        DrawOp::Clip { .. } => "windfoil prototype: clips unsupported",
                        DrawOp::SoftMask { .. } => "windfoil prototype: soft masks unsupported",
                        _ => "windfoil prototype: unsupported draw op",
                    };
                    if !warnings.iter().any(|existing| existing == label) {
                        warnings.push(label.to_string());
                    }
                }
            }
        }

        let target = self.create_target(width, height);
        if instances.is_empty() {
            self.clear_target(&target);
            let rgba = self.readback(&target, width, height);
            return GpuFrame {
                width,
                height,
                rgba,
                warnings,
            };
        }

        let curve_texels = (curves.len() / 4).max(1) as u32;
        let (curves_w, curves_h) = texture_dims(curve_texels);
        let mut curve_data = curves;
        curve_data.resize(curves_w as usize * curves_h as usize * 4, 0.0);
        let curves_texture = self.make_texture(
            curves_w,
            curves_h,
            wgpu::TextureFormat::Rgba32Float,
            bytemuck::cast_slice(&curve_data),
        );
        let curves_view = curves_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let row_texels = ((rows.len() / 4).max(1)) as u32;
        let (rows_w, rows_h) = texture_dims(row_texels);
        let mut row_data = rows;
        row_data.resize(rows_w as usize * rows_h as usize * 4, 0);
        let rows_texture = self.make_texture(
            rows_w,
            rows_h,
            wgpu::TextureFormat::Rgba32Uint,
            bytemuck::cast_slice(&row_data),
        );
        let rows_view = rows_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let uniforms = Uniforms {
            res: [width as f32, height as f32],
            curves_w,
            rows_w,
        };
        let uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-windfoil-uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-windfoil-instances"),
            size: (instances.len() * std::mem::size_of::<Instance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&instance_buffer, 0, bytemuck::cast_slice(&instances));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("torcular-gpu-windfoil-bind"),
            layout: &self.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&curves_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&rows_view),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("torcular-gpu-windfoil-encoder"),
            });
        {
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("torcular-gpu-windfoil-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 1.0,
                            g: 1.0,
                            b: 1.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_vertex_buffer(0, instance_buffer.slice(..));
            pass.draw(0..4, 0..instances.len() as u32);
        }
        self.queue.submit(Some(encoder.finish()));
        let rgba = self.readback(&target, width, height);
        GpuFrame {
            width,
            height,
            rgba,
            warnings,
        }
    }

    fn push_shape(
        &self,
        pieces: Vec<[f32; 6]>,
        fill: [f32; 4],
        even_odd: bool,
        curves: &mut Vec<f32>,
        rows: &mut Vec<u32>,
        instances: &mut Vec<Instance>,
    ) {
        if pieces.is_empty() {
            return;
        }
        let header = band_pieces(&pieces, curves, rows);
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
        instances.push(Instance {
            bbox: [x0, y0, x1, y1],
            color: fill,
            band: [
                header.row_base as f32,
                header.band_count as f32,
                header.band_h,
                header.inv_h,
            ],
            flags: [if even_odd { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        });
    }

    fn make_texture(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        data: &[u8],
    ) -> wgpu::Texture {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("torcular-gpu-windfoil-table"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 16),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        texture
    }

    fn create_target(&self, width: u32, height: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("torcular-gpu-windfoil-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn clear_target(&self, target: &wgpu::Texture) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("torcular-gpu-windfoil-clear"),
            });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("torcular-gpu-windfoil-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 1.0,
                            g: 1.0,
                            b: 1.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn readback(&self, target: &wgpu::Texture, width: u32, height: u32) -> Vec<u8> {
        let bytes_per_row = width * 4;
        let padded = bytes_per_row.div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-windfoil-readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("torcular-gpu-windfoil-readback-encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        let _ = receiver.recv();
        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let start = (row * padded) as usize;
            rgba.extend_from_slice(&mapped[start..start + bytes_per_row as usize]);
        }
        drop(mapped);
        readback.unmap();
        rgba
    }
}

fn texture_dims(texels: u32) -> (u32, u32) {
    let width = texels.min(MAX_TEXTURE_SIDE).max(1);
    let height = texels.div_ceil(width).max(1);
    (width, height)
}

fn to_micro(point: &torcular_display::ClipPoint, origin: torcular_layout::Point) -> torcular_layout::Point {
    torcular_layout::Point {
        x: origin.x + (f64::from(point.x) * 1.0e6).round() as i64,
        y: origin.y + (f64::from(point.y) * 1.0e6).round() as i64,
    }
}

fn path_pieces(segments: &[PathSegment], transform: Affine) -> Vec<[f32; 6]> {
    let map_point = |p: torcular_layout::Point| -> (f32, f32) {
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
    push_monotone_pieces(
        [p0.0, p0.1, cx, cy, p1.0, p1.1],
        pieces,
    );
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
    (
        [c[0], p01, p012, mid],
        [mid, p123, p23, c[3]],
    )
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
        let local = if denom > 0.0 { (t - consumed) / denom } else { 1.0 };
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
    piece_count
        .div_ceil(TARGET_PER_BAND)
        .min(MAX_BANDS)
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
    let t = if (2.0 * a * r1 + b) * want >= 0.0 { r1 } else { r2 };
    t.clamp(0.0, 1.0)
}

fn band_winding_area(
    pieces: &[[f32; 6]],
    bucket: &[usize],
    x0: f64,
    b0: f64,
    b1: f64,
) -> f64 {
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
    let header_band_h = if r > 1 {
        1.0 / inv_h
    } else {
        band_h
    };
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
                curve_out.extend_from_slice(&[
                    p[0], p[1], p[2], p[3], p[4], p[5], 0.0, 0.0,
                ]);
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
        let density = area
            / (f64::from(header_band_h) * f64::from(bx_max - bx_min)).max(1.0e-30);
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

const SHADER: &str = r#"
struct Uniforms {
    res: vec2<f32>,
    curves_w: u32,
    rows_w: u32,
};

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var curves_tex: texture_2d<f32>;
@group(0) @binding(2) var rows_tex: texture_2d<u32>;

const SORT_MIN: u32 = 4u;
const GUARD_PX: f32 = 3.7;
const KERNEL_SKIRT_PX: f32 = 0.625;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rc: vec2<f32>,
    @location(1) @interpolate(flat) bbox: vec4<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) band: vec4<f32>,
    @location(4) @interpolate(flat) fill_rule: f32,
};

@vertex
fn vs(
    @builtin(vertex_index) vi: u32,
    @location(0) bbox: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) band: vec4<f32>,
    @location(3) flags: vec4<f32>,
) -> VsOut {
    let uv = vec2<f32>(f32(vi & 1u), f32(vi >> 1u));
    let em = mix(bbox.xy - vec2<f32>(KERNEL_SKIRT_PX), bbox.zw + vec2<f32>(KERNEL_SKIRT_PX), uv);
    let ndc = em / U.res * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0);
    out.rc = em;
    out.bbox = bbox;
    out.color = color;
    out.band = band;
    out.fill_rule = flags.x;
    return out;
}

fn load_curve_texel(index: u32) -> vec4<f32> {
    let x = index % U.curves_w;
    let y = index / U.curves_w;
    return textureLoad(curves_tex, vec2<i32>(i32(x), i32(y)), 0);
}

fn load_row_texel(index: u32) -> vec4<u32> {
    let x = index % U.rows_w;
    let y = index / U.rows_w;
    return textureLoad(rows_tex, vec2<i32>(i32(x), i32(y)), 0);
}

fn tri_wave(t: f32) -> f32 {
    return 1.0 - abs(1.0 - (t - 2.0 * floor(t * 0.5)));
}

fn shade(color: vec4<f32>, cov: f32) -> vec4<f32> {
    let a = color.a * cov;
    return vec4<f32>(color.rgb * a, a);
}

fn fold_shade(f: f32, fill_rule: f32, color: vec4<f32>) -> vec4<f32> {
    let cov = select(min(abs(f), 1.0), tri_wave(f), fill_rule > 0.5);
    return shade(color, cov);
}

fn integrate_inside(a2: vec2<f32>, a1: vec2<f32>, x0: f32, ta: f32, tb: f32, hx: f32) -> f32 {
    if (tb <= ta) { return 0.0; }
    let tm = 0.5 * (ta + tb);
    let d = 0.5 * (tb - ta);
    let x_mid = (a2.x * tm + a1.x) * tm + x0 + hx;
    let dmid = 2.0 * a2 * tm + a1;
    return 2.0 * d * x_mid * dmid.y + (2.0 * d * d * d / 3.0) * (a2.x * dmid.y + 2.0 * a2.y * dmid.x);
}

fn integrate_piece(q1: vec2<f32>, q2: vec2<f32>, q3: vec2<f32>, lo: f32, hi: f32, hx: f32) -> f32 {
    let a2 = q1 - 2.0 * q2 + q3;
    let a1 = 2.0 * (q2 - q1);
    let y_rising = q3.y >= q1.y;
    let x_rising = q3.x >= q1.x;
    let A2 = a2.yyxx;
    let A1 = a1.yyxx;
    let V = vec4<f32>(select(vec2<f32>(hi, lo), vec2<f32>(lo, hi), y_rising), -hx, hx);
    let R = vec2<bool>(y_rising, x_rising).xxyy;
    let SG = select(vec4<f32>(-1.0), vec4<f32>(1.0), R);
    let C = q1.yyxx - V;
    let sat0 = (C * SG) >= vec4<f32>(0.0);
    let sat1 = ((q3.yyxx - V) * SG) <= vec4<f32>(0.0);
    let disc = max(A1 * A1 - 4.0 * A2 * C, vec4<f32>(0.0));
    let sq = sqrt(disc);
    let qq = -0.5 * (A1 + select(-sq, sq, A1 >= vec4<f32>(0.0)));
    let use_r1 = (A1 < vec4<f32>(0.0)) == R;
    let num = select(C, qq, use_r1);
    let den = select(qq, A2, use_r1);
    let valid = den != vec4<f32>(0.0);
    let t_raw = clamp(
        select(vec4<f32>(0.0), num / select(vec4<f32>(1.0), den, valid), valid),
        vec4<f32>(0.0),
        vec4<f32>(1.0),
    );
    let T = select(select(t_raw, vec4<f32>(1.0), sat1), vec4<f32>(0.0), sat0);
    if (T.y <= T.x) { return 0.0; }
    let tc = clamp(T.zw, T.xx, T.yy);
    let t1 = select(tc.y, tc.x, x_rising);
    let t2 = max(select(tc.x, tc.y, x_rising), t1);
    var acc = integrate_inside(a2, a1, q1.x, t1, t2, hx);
    let rab = select(vec2<f32>(T.x, t1), vec2<f32>(t2, T.y), x_rising);
    let d = max(rab.y - rab.x, 0.0);
    let tm = 0.5 * (rab.x + rab.y);
    acc = acc + d * (2.0 * a2.y * tm + a1.y) * (2.0 * hx);
    return acc;
}

fn clipped_dy(y1: f32, y3: f32, wlo: f32, whi: f32) -> f32 {
    return clamp(y3, wlo, whi) - clamp(y1, wlo, whi);
}

fn integrate_band(start: u32, count: u32, rc: vec2<f32>, wlo: f32, whi: f32, sx: f32) -> f32 {
    var acc: f32 = 0.0;
    let hx = sx * 0.5;
    let sorted = count > SORT_MIN;
    let coord_ulp = max(abs(rc.x), abs(rc.y)) * 1.2e-7;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let piece = start + i;
        let t0 = load_curve_texel(piece * 2u);
        let t1 = load_curve_texel(piece * 2u + 1u);
        let q1 = t0.xy - rc;
        let q3 = t1.xy - rc;
        let x_hull_max = max(q1.x, q3.x);
        if (x_hull_max <= -hx) {
            if (sorted) { break; }
            continue;
        }
        let py_lo = min(q1.y, q3.y);
        let py_hi = max(q1.y, q3.y);
        let lo = max(wlo, py_lo);
        let hi = min(whi, py_hi);
        if (hi <= lo) { continue; }
        let x_hull_min = min(q1.x, q3.x);
        if (x_hull_min >= hx) {
            acc = acc + sx * clipped_dy(q1.y, q3.y, wlo, whi);
            continue;
        }
        if (x_hull_max - x_hull_min + (py_hi - py_lo) <= coord_ulp * 16.0) {
            let xm = clamp((q1.x + q3.x) * 0.5, -hx, hx) + hx;
            acc = acc + xm * clipped_dy(q1.y, q3.y, wlo, whi);
            continue;
        }
        let q2 = t0.zw - rc;
        acc = acc + integrate_piece(q1, q2, q3, lo, hi, hx);
    }
    return acc;
}

fn band_index(dy: f32, invH: f32, R: u32) -> u32 {
    return u32(clamp(floor(dy * invH), 0.0, f32(R) - 1.0));
}

fn band_edges(base: f32, ri: u32, bandH: f32) -> vec2<f32> {
    return base + vec2<f32>(f32(ri), f32(ri) + 1.0) * bandH;
}

fn overlap1d(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    return max(min(a1, b1) - max(a0, b0), 0.0);
}

fn integrate_face(band: vec4<f32>, y0: f32, rc: vec2<f32>, s: vec2<f32>) -> f32 {
    let rowBase = u32(band.x);
    let R = u32(band.y);
    let bandH = band.z;
    let invH = band.w;
    let sy2 = s.y * 0.5;
    let dy0 = y0 - rc.y;
    let ri0 = band_index(-dy0 - sy2, invH, R);
    let ri1 = band_index(-dy0 + sy2, invH, R);
    var f_int: f32 = 0.0;
    for (var ri: u32 = ri0; ri <= ri1; ri = ri + 1u) {
        var w_lo = -sy2;
        var w_hi = sy2;
        if (R > 1u) {
            let e = band_edges(dy0, ri, bandH);
            w_lo = max(w_lo, e.x);
            w_hi = min(w_hi, e.y);
        }
        if (w_hi <= w_lo) { continue; }
        let row = load_row_texel((rowBase + ri) * 2u);
        f_int = f_int + integrate_band(row.x, row.y, rc, w_lo, w_hi, s.x);
    }
    return f_int;
}

fn profile_face(band: vec4<f32>, bbox: vec4<f32>, rc: vec2<f32>, s: vec2<f32>) -> f32 {
    let pixLo = rc - s * 0.5;
    let pixHi = rc + s * 0.5;
    if (overlap1d(pixLo.x, pixHi.x, bbox.x, bbox.z) <= 0.0) { return 0.0; }
    let rowBase = u32(band.x);
    let R = u32(band.y);
    let bandH = band.z;
    let invH = band.w;
    let y0 = bbox.y;
    let ri0 = band_index(pixLo.y - y0, invH, R);
    let ri1 = band_index(pixHi.y - y0, invH, R);
    var ink: f32 = 0.0;
    for (var ri: u32 = ri0; ri <= ri1; ri = ri + 1u) {
        let t0 = load_row_texel((rowBase + ri) * 2u);
        let t1 = load_row_texel((rowBase + ri) * 2u + 1u);
        let e = band_edges(y0, ri, bandH);
        let oy = overlap1d(pixLo.y, pixHi.y, e.x, e.y);
        let ox = overlap1d(pixLo.x, pixHi.x, bitcast<f32>(t0.w), bitcast<f32>(t1.x));
        ink = ink + bitcast<f32>(t0.z) * oy * ox;
    }
    return ink;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let rc = in.rc;
    let s = max(fwidth(rc), vec2<f32>(1e-9));
    if (all(s * GUARD_PX >= in.bbox.zw - in.bbox.xy)) {
        return fold_shade(profile_face(in.band, in.bbox, rc, s) / (s.x * s.y), in.fill_rule, in.color);
    }
    return fold_shade(integrate_face(in.band, in.bbox.y, rc, s) / (s.x * s.y), in.fill_rule, in.color);
}
"#;
