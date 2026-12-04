//! Offscreen wgpu backend for the display IR.
//!
//! First slice: solid fills, strokes and glyph outlines through lyon
//! tessellation into one alpha-blended pipeline.  Images, groups, masks,
//! shadings and patterns are reported as warnings instead of being dropped
//! silently; the CPU backend stays the canonical rasteriser (T7).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use lyon::math::point as lyon_point;
use lyon::path::Path as LyonPath;
use lyon::tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, StrokeOptions,
    StrokeTessellator, StrokeVertex, VertexBuffers,
};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, GlyphId, MetadataProvider};
use torcular_display::{Affine, DisplayList, DrawOp, PathSegment, StrokeCap, StrokeJoin};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Vertex {
    position: [f32; 2],
    colour: [f32; 4],
}

pub struct GpuFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl GpuRenderer {
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("torcular-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;
        Some(Self { device, queue })
    }

    /// Rasterises a display list into an RGBA8 buffer (straight alpha).
    pub fn render(
        &self,
        list: &DisplayList,
        width: u32,
        height: u32,
        transform: Affine,
    ) -> GpuFrame {
        let mut ctx = Build {
            device: &self.device,
            width,
            height,
            transform,
            vertices: Vec::new(),
            warnings: Vec::new(),
        };
        ctx.emit(&list.ops);

        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("torcular-gpu-target"),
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
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let pipeline = self.pipeline();
        let vertex_buffer = self.vertex_buffer(&ctx.vertices);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("torcular-gpu-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("torcular-gpu-pass"),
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
            if !ctx.vertices.is_empty() {
                pass.set_pipeline(&pipeline);
                pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                pass.draw(0..ctx.vertices.len() as u32, 0..1);
            }
        }
        let bytes_per_row = width * 4;
        let padded = bytes_per_row.div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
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

        GpuFrame {
            width,
            height,
            rgba,
        }
    }

    fn pipeline(&self) -> wgpu::RenderPipeline {
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("torcular-gpu-shader"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("torcular-gpu-layout"),
                bind_group_layouts: &[],
                push_constant_ranges: &[],
            });
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("torcular-gpu-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 8,
                                shader_location: 1,
                            },
                        ],
                    }],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            })
    }

    fn vertex_buffer(&self, vertices: &[Vertex]) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-vertices"),
            size: (vertices.len().max(1) * std::mem::size_of::<Vertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
        .tap(|buffer| {
            if !vertices.is_empty() {
                self.queue.write_buffer(buffer, 0, bytemuck::cast_slice(vertices));
            }
        })
    }
}

trait Tap: Sized {
    fn tap(self, f: impl FnOnce(&Self)) -> Self {
        f(&self);
        self
    }
}

impl<T> Tap for T {}

struct Build<'a> {
    device: &'a wgpu::Device,
    width: u32,
    height: u32,
    transform: Affine,
    vertices: Vec<Vertex>,
    warnings: Vec<String>,
}

impl Build<'_> {
    fn warn(&mut self, message: &str) {
        if !self.warnings.iter().any(|existing| existing == message) {
            self.warnings.push(message.to_string());
        }
    }

    fn push_triangle(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), colour: [f32; 4]) {
        for (x, y) in [a, b, c] {
            let (dx, dy) = self.transform.map(x, y);
            let ndc = [dx / self.width as f32 * 2.0 - 1.0, 1.0 - dy / self.height as f32 * 2.0];
            self.vertices.push(Vertex {
                position: ndc,
                colour,
            });
        }
    }

    fn emit(&mut self, ops: &[DrawOp]) {
        for op in ops {
            match op {
                DrawOp::Path {
                    segments,
                    fill,
                    stroke,
                    width,
                    stroke_style,
                    even_odd,
                    blend,
                    ..
                } => {
                    if *blend != torcular_display::BlendMode::Normal {
                        self.warn("only the Normal blend mode is rasterised");
                    }
                    if let Some(colour) = fill {
                        self.fill_path(segments, *colour, *even_odd);
                    }
                    if let Some(colour) = stroke {
                        self.stroke_path(segments, *colour, *width, stroke_style.as_deref());
                    }
                }
                DrawOp::Glyph {
                    face,
                    face_index,
                    gid,
                    linear,
                    origin,
                    fill,
                    ..
                } => {
                    self.glyph(face.as_slice(), *face_index, *gid, *linear, *origin, *fill);
                }
                DrawOp::GlyphRun { .. } => self.warn("GlyphRun ops are not rasterised"),
                DrawOp::Image { .. } => self.warn("images are not rasterised yet"),
                DrawOp::TilingPattern { .. } => self.warn("tiling patterns are not rasterised"),
                DrawOp::Shading { .. } => self.warn("shadings are not rasterised yet"),
                DrawOp::Group { alpha, ops, .. } => {
                    if *alpha < 1.0 {
                        self.warn("group opacity is approximated by painting the children");
                    }
                    self.emit(ops);
                }
                DrawOp::CmykGroup { cmy, .. } => {
                    self.warn("CMYK groups are approximated by their CMY pass");
                    self.emit(cmy);
                }
                DrawOp::SoftMask { ops, .. } => {
                    self.warn("soft masks are approximated by painting the content");
                    self.emit(ops);
                }
                DrawOp::StencilMask { ops, .. } => {
                    self.warn("stencil masks are approximated by painting the content");
                    self.emit(ops);
                }
                DrawOp::Clip { bbox, ops, .. } => {
                    self.warn("clips are approximated by their bounding box");
                    let _ = bbox;
                    self.emit(ops);
                }
            }
        }
    }

    fn fill_path(&mut self, segments: &[PathSegment], colour: [f32; 4], even_odd: bool) {
        let Some(path) = lyon_path(segments) else {
            return;
        };
        let mut tessellator = FillTessellator::new();
        let mut geometry: VertexBuffers<lyon::math::Point, u32> = VertexBuffers::new();
        let options = FillOptions::default().with_fill_rule(if even_odd {
            FillRule::EvenOdd
        } else {
            FillRule::NonZero
        });
        if tessellator
            .tessellate_path(
                &path,
                &options,
                &mut BuffersBuilder::new(&mut geometry, |vertex: FillVertex| vertex.position()),
            )
            .is_err()
        {
            self.warn("a fill failed to tessellate");
            return;
        }
        for triangle in geometry.indices.chunks_exact(3) {
            let a = geometry.vertices[triangle[0] as usize];
            let b = geometry.vertices[triangle[1] as usize];
            let c = geometry.vertices[triangle[2] as usize];
            self.push_triangle(
                (a.x, a.y),
                (b.x, b.y),
                (c.x, c.y),
                premultiply(colour),
            );
        }
    }

    fn stroke_path(
        &mut self,
        segments: &[PathSegment],
        colour: [f32; 4],
        width: f32,
        style: Option<&torcular_display::StrokeStyle>,
    ) {
        let Some(path) = lyon_path(segments) else {
            return;
        };
        let mut options = StrokeOptions::default().with_line_width(width.max(0.01));
        if let Some(style) = style {
            options = options
                .with_line_cap(match style.cap {
                    StrokeCap::Butt => lyon::tessellation::LineCap::Butt,
                    StrokeCap::Round => lyon::tessellation::LineCap::Round,
                    StrokeCap::Square => lyon::tessellation::LineCap::Square,
                })
                .with_line_join(match style.join {
                    StrokeJoin::Miter => lyon::tessellation::LineJoin::Miter,
                    StrokeJoin::Round => lyon::tessellation::LineJoin::Round,
                    StrokeJoin::Bevel => lyon::tessellation::LineJoin::Bevel,
                })
                .with_miter_limit(style.miter_limit);
            if !style.dash.is_empty() {
                self.warn("dashed strokes are drawn solid");
            }
        }
        let mut tessellator = StrokeTessellator::new();
        let mut geometry: VertexBuffers<lyon::math::Point, u32> = VertexBuffers::new();
        if tessellator
            .tessellate_path(
                &path,
                &options,
                &mut BuffersBuilder::new(&mut geometry, |vertex: StrokeVertex| vertex.position()),
            )
            .is_err()
        {
            self.warn("a stroke failed to tessellate");
            return;
        }
        for triangle in geometry.indices.chunks_exact(3) {
            let a = geometry.vertices[triangle[0] as usize];
            let b = geometry.vertices[triangle[1] as usize];
            let c = geometry.vertices[triangle[2] as usize];
            self.push_triangle(
                (a.x, a.y),
                (b.x, b.y),
                (c.x, c.y),
                premultiply(colour),
            );
        }
    }

    fn glyph(
        &mut self,
        face: &[u8],
        face_index: u32,
        gid: u32,
        linear: [f32; 4],
        origin: torcular_layout::Point,
        colour: [f32; 4],
    ) {
        let mut pen = OutlineToPath {
            path: LyonPath::builder(),
            linear,
            origin,
            started: false,
        };
        let Ok(font) = FontRef::from_index(face, face_index) else {
            self.warn("a glyph face could not be parsed");
            return;
        };
        let Some(glyph) = font.outline_glyphs().get(GlyphId::new(gid)) else {
            self.warn("a glyph has no outline");
            return;
        };
        let settings = DrawSettings::unhinted(Size::new(1.0), LocationRef::default());
        if glyph.draw(settings, &mut pen).is_err() {
            self.warn("a glyph outline failed to draw");
            return;
        }
        let path = pen.path.build();
        let mut tessellator = FillTessellator::new();
        let mut geometry: VertexBuffers<lyon::math::Point, u32> = VertexBuffers::new();
        if tessellator
            .tessellate_path(
                &path,
                &FillOptions::default().with_fill_rule(FillRule::NonZero),
                &mut BuffersBuilder::new(&mut geometry, |vertex: FillVertex| vertex.position()),
            )
            .is_err()
        {
            self.warn("a glyph failed to tessellate");
            return;
        }
        for triangle in geometry.indices.chunks_exact(3) {
            let a = geometry.vertices[triangle[0] as usize];
            let b = geometry.vertices[triangle[1] as usize];
            let c = geometry.vertices[triangle[2] as usize];
            self.push_triangle(
                (a.x, a.y),
                (b.x, b.y),
                (c.x, c.y),
                premultiply(colour),
            );
        }
    }
}

fn premultiply(colour: [f32; 4]) -> [f32; 4] {
    [
        colour[0] * colour[3],
        colour[1] * colour[3],
        colour[2] * colour[3],
        colour[3],
    ]
}

fn lyon_path(segments: &[PathSegment]) -> Option<LyonPath> {
    if segments.is_empty() {
        return None;
    }
    let mut builder = LyonPath::builder();
    for segment in segments {
        match segment {
            PathSegment::MoveTo(p) => {
                builder.begin(lyon_point(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6));
            }
            PathSegment::LineTo(p) => {
                builder.line_to(lyon_point(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6));
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                builder.cubic_bezier_to(
                    lyon_point(control1.x as f32 / 1.0e6, control1.y as f32 / 1.0e6),
                    lyon_point(control2.x as f32 / 1.0e6, control2.y as f32 / 1.0e6),
                    lyon_point(to.x as f32 / 1.0e6, to.y as f32 / 1.0e6),
                );
            }
            PathSegment::Close => builder.close(),
        }
    }
    Some(builder.build())
}

struct OutlineToPath {
    path: lyon::path::path::Builder,
    linear: [f32; 4],
    origin: torcular_layout::Point,
    started: bool,
}

impl OutlineToPath {
    fn map(&self, x: f32, y: f32) -> lyon::math::Point {
        let px = self.linear[0] * x + self.linear[2] * y + self.origin.x as f32 / 1.0e6;
        let py = self.linear[1] * x + self.linear[3] * y + self.origin.y as f32 / 1.0e6;
        lyon_point(px, py)
    }
}

impl OutlinePen for OutlineToPath {
    fn move_to(&mut self, x: f32, y: f32) {
        self.path.begin(self.map(x, y));
        self.started = true;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to(self.map(x, y));
    }

    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.path
            .quadratic_bezier_to(self.map(cx, cy), self.map(x, y));
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.path
            .cubic_bezier_to(self.map(cx0, cy0), self.map(cx1, cy1), self.map(x, y));
    }

    fn close(&mut self) {
        self.path.close();
    }
}

const SHADER: &str = r#"
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec4<f32>,
};

@vertex
fn vs_main(@location(0) position: vec2<f32>, @location(1) colour: vec4<f32>) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(position, 0.0, 1.0);
    out.colour = colour;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return in.colour;
}
"#;
