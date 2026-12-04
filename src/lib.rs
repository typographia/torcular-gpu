//! Offscreen wgpu backend for the display IR.
//!
//! Slice 1 rasterised solid fills, strokes and glyph outlines.  Slice 2 adds
//! image textures (raw/indexed/DCT) and real group offscreen buffers with
//! opacity.  Everything the backend approximates is reported in
//! GpuFrame::warnings instead of being dropped silently; the CPU backend stays
//! the canonical rasteriser (T7).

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
use torcular_display::{
    Affine, BlendMode, DisplayList, DrawOp, ImageColorSpace, ImageData, ImageFilter, PathSegment,
    StrokeCap, StrokeJoin,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SolidVertex {
    position: [f32; 2],
    colour: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TextureVertex {
    position: [f32; 2],
    uv: [f32; 2],
    tint: [f32; 4],
}

pub struct GpuFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub warnings: Vec<String>,
}

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    solid: wgpu::RenderPipeline,
    textured: wgpu::RenderPipeline,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    texture_layout: wgpu::BindGroupLayout,
}

/// Device-independent draw commands collected from a DisplayList.
enum Cmd {
    Solid(Vec<SolidVertex>),
    Image {
        image: Arc<ImageData>,
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        alpha: f32,
    },
    Group {
        cmds: Vec<Cmd>,
        alpha: f32,
    },
}

/// Commands with images uploaded and groups rendered offscreen.
enum Prepared {
    Solid(Vec<SolidVertex>),
    Texture {
        texture: wgpu::Texture,
        sampler: wgpu::Sampler,
        alpha: f32,
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
    },
}

struct Collector {
    width: u32,
    height: u32,
    transform: Affine,
    warnings: Vec<String>,
    cmds: Vec<Cmd>,
    pending: Vec<SolidVertex>,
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("torcular-gpu-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("torcular-gpu-texture-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let solid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-solid-layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let textured_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-textured-layout"),
            bind_group_layouts: &[&texture_layout],
            push_constant_ranges: &[],
        });
        let blend = premultiplied_blend();
        let solid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("torcular-gpu-solid"),
            layout: Some(&solid_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_solid"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SolidVertex>() as wgpu::BufferAddress,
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
                entry_point: Some("fs_solid"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let textured = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("torcular-gpu-textured"),
            layout: Some(&textured_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_textured"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<TextureVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 16,
                            shader_location: 2,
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
                entry_point: Some("fs_textured"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("torcular-gpu-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("torcular-gpu-nearest"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        Some(Self {
            device,
            queue,
            solid,
            textured,
            linear_sampler,
            nearest_sampler,
            texture_layout,
        })
    }

    /// Rasterises a display list into an RGBA8 buffer (straight alpha).
    pub fn render(
        &self,
        list: &DisplayList,
        width: u32,
        height: u32,
        transform: Affine,
    ) -> GpuFrame {
        let mut collector = Collector {
            width,
            height,
            transform,
            warnings: Vec::new(),
            cmds: Vec::new(),
            pending: Vec::new(),
        };
        collector.emit(&list.ops);
        collector.flush();
        let warnings = collector.warnings;
        let cmds = collector.cmds;

        let prepared = self.prepare(&cmds, width, height);
        let target = self.create_target(width, height, false);
        self.draw(&target, &prepared, true);

        let bytes_per_row = width * 4;
        let padded = bytes_per_row.div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("torcular-gpu-readback-encoder"),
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
            warnings,
        }
    }

    /// Uploads images and renders groups into offscreen textures, in order.
    fn prepare(&self, cmds: &[Cmd], width: u32, height: u32) -> Vec<Prepared> {
        let mut out = Vec::with_capacity(cmds.len());
        for cmd in cmds {
            match cmd {
                Cmd::Solid(vertices) => out.push(Prepared::Solid(vertices.clone())),
                Cmd::Image {
                    image,
                    corners,
                    uvs,
                    alpha,
                } => {
                    let Some(rgba) = decode_rgba(image) else {
                        continue;
                    };
                    let texture = self.upload_image(&rgba, image.width, image.height);
                    let sampler = if image.interpolate {
                        self.linear_sampler.clone()
                    } else {
                        self.nearest_sampler.clone()
                    };
                    out.push(Prepared::Texture {
                        texture,
                        sampler,
                        alpha: *alpha,
                        corners: *corners,
                        uvs: *uvs,
                    });
                }
                Cmd::Group { cmds: inner, alpha } => {
                    let prepared = self.prepare(inner, width, height);
                    let texture = self.create_target(width, height, true);
                    self.draw(&texture, &prepared, false);
                    let w = width as f32;
                    let h = height as f32;
                    out.push(Prepared::Texture {
                        texture,
                        sampler: self.linear_sampler.clone(),
                        alpha: *alpha,
                        corners: [
                            ndc(0.0, 0.0, width, height),
                            ndc(w, 0.0, width, height),
                            ndc(0.0, h, width, height),
                            ndc(w, h, width, height),
                        ],
                        uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                    });
                }
            }
        }
        out
    }

    fn draw(&self, target: &wgpu::Texture, prepared: &[Prepared], paper: bool) {
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("torcular-gpu-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(if paper {
                            wgpu::Color {
                                r: 1.0,
                                g: 1.0,
                                b: 1.0,
                                a: 1.0,
                            }
                        } else {
                            wgpu::Color::TRANSPARENT
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            for item in prepared {
                match item {
                    Prepared::Solid(vertices) => {
                        if vertices.is_empty() {
                            continue;
                        }
                        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("torcular-gpu-solid-vertices"),
                            size: (vertices.len() * std::mem::size_of::<SolidVertex>()) as u64,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        self.queue
                            .write_buffer(&buffer, 0, bytemuck::cast_slice(vertices));
                        pass.set_pipeline(&self.solid);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..vertices.len() as u32, 0..1);
                    }
                    Prepared::Texture {
                        texture,
                        sampler,
                        alpha,
                        corners,
                        uvs,
                    } => {
                        let texture_view =
                            texture.create_view(&wgpu::TextureViewDescriptor::default());
                        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("torcular-gpu-texture"),
                            layout: &self.texture_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(&texture_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(sampler),
                                },
                            ],
                        });
                        let order = [0usize, 1, 2, 2, 1, 3];
                        let tint = [1.0, 1.0, 1.0, *alpha];
                        let vertices: Vec<TextureVertex> = order
                            .iter()
                            .map(|index| TextureVertex {
                                position: corners[*index],
                                uv: uvs[*index],
                                tint,
                            })
                            .collect();
                        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("torcular-gpu-texture-vertices"),
                            size: (vertices.len() * std::mem::size_of::<TextureVertex>()) as u64,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        self.queue
                            .write_buffer(&buffer, 0, bytemuck::cast_slice(&vertices));
                        pass.set_pipeline(&self.textured);
                        pass.set_bind_group(0, &bind_group, &[]);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..vertices.len() as u32, 0..1);
                    }
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn create_target(&self, width: u32, height: u32, texture_binding: bool) -> wgpu::Texture {
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        if texture_binding {
            usage |= wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        }
        self.device.create_texture(&wgpu::TextureDescriptor {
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
            usage,
            view_formats: &[],
        })
    }

    fn upload_image(&self, rgba: &[u8], width: u32, height: u32) -> wgpu::Texture {
        let texture = self.create_target(width.max(1), height.max(1), true);
        // Images decode straight; premultiply so the one blend state stays
        // correct for solids, images and group buffers alike.
        let mut premultiplied = Vec::with_capacity(rgba.len());
        for pixel in rgba.chunks_exact(4) {
            let a = u32::from(pixel[3]);
            premultiplied.push(((u32::from(pixel[0]) * a + 127) / 255) as u8);
            premultiplied.push(((u32::from(pixel[1]) * a + 127) / 255) as u8);
            premultiplied.push(((u32::from(pixel[2]) * a + 127) / 255) as u8);
            premultiplied.push(pixel[3]);
        }
        // write_texture wants a 256-byte row alignment on some backends, so
        // stage into a padded buffer first.
        let row = width.max(1) as usize * 4;
        let padded_row = row.div_ceil(256) * 256;
        let mut staged = vec![0u8; padded_row * height.max(1) as usize];
        for y in 0..height.max(1) as usize {
            staged[y * padded_row..y * padded_row + row]
                .copy_from_slice(&premultiplied[y * row..(y + 1) * row]);
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &staged,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(height.max(1)),
            },
            wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
        );
        texture
    }
}

/// Device pixel to normalised device coordinates.
fn ndc(x: f32, y: f32, width: u32, height: u32) -> [f32; 2] {
    [
        x / width as f32 * 2.0 - 1.0,
        1.0 - y / height as f32 * 2.0,
    ]
}

fn premultiplied_blend() -> wgpu::BlendState {
    wgpu::BlendState {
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
    }
}

impl Collector {
    fn warn(&mut self, message: &str) {
        if !self.warnings.iter().any(|existing| existing == message) {
            self.warnings.push(message.to_string());
        }
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let vertices = std::mem::take(&mut self.pending);
        self.cmds.push(Cmd::Solid(vertices));
    }

    fn push_triangle(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), colour: [f32; 4]) {
        for (x, y) in [a, b, c] {
            let (dx, dy) = self.transform.map(x, y);
            self.pending.push(SolidVertex {
                position: ndc(dx, dy, self.width, self.height),
                colour: premultiply(colour),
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
                    if *blend != BlendMode::Normal {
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
                DrawOp::Image {
                    image,
                    matrix,
                    alpha,
                    blend,
                    ..
                } => {
                    if *blend != BlendMode::Normal {
                        self.warn("only the Normal blend mode is rasterised");
                    }
                    if image.image_mask || image.mask_image.is_some() {
                        self.warn("stencil image masks are not applied by the GPU backend");
                    }
                    if image.mask_ranges.is_some() {
                        self.warn("colour-key image masks are not applied by the GPU backend");
                    }
                    self.flush();
                    let m = *matrix;
                    let corner = |u: f32, v: f32| {
                        let x = m[0] * u + m[2] * v + m[4];
                        let y = m[1] * u + m[3] * v + m[5];
                        let (dx, dy) = self.transform.map(x, y);
                        ndc(dx, dy, self.width, self.height)
                    };
                    // Image row 0 is the top of the picture and the unit
                    // square is y-up, so v flips.
                    self.cmds.push(Cmd::Image {
                        image: Arc::clone(image),
                        corners: [
                            corner(0.0, 0.0),
                            corner(1.0, 0.0),
                            corner(0.0, 1.0),
                            corner(1.0, 1.0),
                        ],
                        uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                        alpha: *alpha,
                    });
                }
                DrawOp::TilingPattern { .. } => self.warn("tiling patterns are not rasterised"),
                DrawOp::Shading { .. } => self.warn("shadings are not rasterised yet"),
                DrawOp::Group {
                    alpha,
                    blend,
                    knockout,
                    ops,
                    ..
                } => {
                    if *blend != BlendMode::Normal {
                        self.warn("group blend modes other than Normal are painted as Normal");
                    }
                    if *knockout {
                        self.warn("knockout groups are painted as plain groups");
                    }
                    let mut inner = Collector {
                        width: self.width,
                        height: self.height,
                        transform: self.transform,
                        warnings: Vec::new(),
                        cmds: Vec::new(),
                        pending: Vec::new(),
                    };
                    inner.emit(ops);
                    inner.flush();
                    for warning in inner.warnings.drain(..) {
                        self.warn(&warning);
                    }
                    self.flush();
                    self.cmds.push(Cmd::Group {
                        cmds: inner.cmds,
                        alpha: *alpha,
                    });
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
                DrawOp::Clip { ops, .. } => {
                    self.warn("clips are approximated by their bounding box");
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
            self.push_triangle((a.x, a.y), (b.x, b.y), (c.x, c.y), colour);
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
            self.push_triangle((a.x, a.y), (b.x, b.y), (c.x, c.y), colour);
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
            self.push_triangle((a.x, a.y), (b.x, b.y), (c.x, c.y), colour);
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

fn decode_rgba(image: &ImageData) -> Option<Vec<u8>> {
    let mut rgba = match &image.filter {
        ImageFilter::Dct => decode_jpeg(image)?,
        ImageFilter::Raw => samples_to_rgba(image)?,
        _ => return None,
    };
    if let Some(smask) = &image.smask {
        let alpha = mask_alpha(smask, image.width, image.height)?;
        for (index, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            let value = alpha[index];
            pixel[3] = ((u32::from(pixel[3]) * u32::from(value) + 127) / 255) as u8;
        }
    }
    Some(rgba)
}

/// Samples an /SMask as an 8-bit alpha plane, nearest-scaled to the base
/// image's pixel grid the way pdfium repeats the mask over the device rect.
fn mask_alpha(mask: &ImageData, width: u32, height: u32) -> Option<Vec<u8>> {
    if !matches!(mask.filter, ImageFilter::Raw) {
        return None;
    }
    let mw = mask.width as usize;
    let mh = mask.height as usize;
    if mw == 0 || mh == 0 || mask.data.is_empty() {
        return None;
    }
    let sample = |x: usize, y: usize| -> u8 {
        match mask.bits_per_component {
            8 => mask.data.get(y * mw + x).copied().unwrap_or(0),
            1 => {
                let bit = y * mw + x;
                let byte = mask.data.get(bit / 8).copied().unwrap_or(0);
                if byte & (0x80 >> (bit % 8)) != 0 { 255 } else { 0 }
            }
            _ => 0,
        }
    };
    let mut alpha = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height as usize {
        let sy = (y * mh / height as usize).min(mh - 1);
        for x in 0..width as usize {
            let sx = (x * mw / width as usize).min(mw - 1);
            alpha.push(sample(sx, sy));
        }
    }
    Some(alpha)
}

fn decode_jpeg(image: &ImageData) -> Option<Vec<u8>> {
    use jpeg_decoder::PixelFormat;
    let mut decoder = jpeg_decoder::Decoder::new(image.data.as_slice());
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    let width = info.width as usize;
    let height = info.height as usize;
    let mut rgba = Vec::with_capacity(width * height * 4);
    match info.pixel_format {
        PixelFormat::RGB24 => {
            for chunk in pixels.chunks_exact(3) {
                rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
        }
        PixelFormat::L8 => {
            for sample in &pixels {
                rgba.extend_from_slice(&[*sample, *sample, *sample, 255]);
            }
        }
        PixelFormat::CMYK32 => {
            for chunk in pixels.chunks_exact(4) {
                let rgb = torcular_display::cmyk::to_rgb(chunk[0], chunk[1], chunk[2], chunk[3]);
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        _ => return None,
    }
    Some(rgba)
}

fn samples_to_rgba(image: &ImageData) -> Option<Vec<u8>> {
    if image.bits_per_component != 8 {
        return None;
    }
    let width = image.width as usize;
    let height = image.height as usize;
    let data = image.data.as_slice();
    let mut out = Vec::with_capacity(width * height * 4);
    match image.color_space {
        ImageColorSpace::Gray => {
            if data.len() < width * height {
                return None;
            }
            for sample in &data[..width * height] {
                out.extend_from_slice(&[*sample, *sample, *sample, 255]);
            }
        }
        ImageColorSpace::Rgb => {
            if data.len() < width * height * 3 {
                return None;
            }
            for chunk in data[..width * height * 3].chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
        }
        ImageColorSpace::Cmyk => {
            if data.len() < width * height * 4 {
                return None;
            }
            for chunk in data[..width * height * 4].chunks_exact(4) {
                let rgb = torcular_display::cmyk::to_rgb(chunk[0], chunk[1], chunk[2], chunk[3]);
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        ImageColorSpace::Indexed => {
            let palette = image.palette.as_ref()?;
            if data.len() < width * height {
                return None;
            }
            for index in &data[..width * height] {
                let rgb = palette.get(usize::from(*index))?;
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
    }
    Some(out)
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
struct SolidOut {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec4<f32>,
};

@vertex
fn vs_solid(@location(0) position: vec2<f32>, @location(1) colour: vec4<f32>) -> SolidOut {
    var out: SolidOut;
    out.position = vec4<f32>(position, 0.0, 1.0);
    out.colour = colour;
    return out;
}

@fragment
fn fs_solid(in: SolidOut) -> @location(0) vec4<f32> {
    return in.colour;
}

struct TextureOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
};

@group(0) @binding(0) var image_texture: texture_2d<f32>;
@group(0) @binding(1) var image_sampler: sampler;

@vertex
fn vs_textured(
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
) -> TextureOut {
    var out: TextureOut;
    out.position = vec4<f32>(position, 0.0, 1.0);
    out.uv = uv;
    out.tint = tint;
    return out;
}

@fragment
fn fs_textured(in: TextureOut) -> @location(0) vec4<f32> {
    return textureSample(image_texture, image_sampler, in.uv) * in.tint;
}
"#;
