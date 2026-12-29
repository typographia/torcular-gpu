//! Offscreen wgpu backend for the display IR.
//!
//! Slice 1 rasterised solid fills, strokes and glyph outlines.  Slice 2 adds
//! image textures (raw/indexed/DCT) and real group offscreen buffers with
//! opacity.  Everything the backend approximates is reported in
//! GpuFrame::warnings instead of being dropped silently; the CPU backend stays
//! the canonical rasteriser (T7).

#[cfg(feature = "windfoil")]
pub mod windfoil;
#[cfg(feature = "windfoil")]
pub mod windfoil_glsl;
#[cfg(feature = "windfoil")]
pub mod windfoil_scene;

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
    Affine, BlendMode, Bpc, DisplayList, DrawOp, GlyphSnap, IccProfile, ImageColorSpace, ImageData,
    ImageFilter, PathSegment, ShadingData, ShadingKind, StrokeCap, StrokeJoin,
};
use torcular_layout::Rect;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SolidVertex {
    position: [f32; 2],
    colour: [f32; 4],
    seg: [f32; 4],
    clip: [f32; 2],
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
    solid: Vec<wgpu::RenderPipeline>,
    solid_single: Vec<wgpu::RenderPipeline>,
    fill_layout: wgpu::BindGroupLayout,
    fill_binding: std::cell::RefCell<Option<(wgpu::Buffer, wgpu::BindGroup)>>,
    textured: Vec<wgpu::RenderPipeline>,
    textured_single: Vec<wgpu::RenderPipeline>,
    masked: wgpu::RenderPipeline,
    masked_single: wgpu::RenderPipeline,
    blend: wgpu::RenderPipeline,
    blend_params_layout: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    nearest_min_sampler: wgpu::Sampler,
    repeat_sampler: wgpu::Sampler,
    texture_layout: wgpu::BindGroupLayout,
    max_texture: u32,
    warnings: std::cell::RefCell<Vec<String>>,
}

/// Device-independent draw commands collected from a DisplayList.
enum Cmd {
    Solid(Vec<SolidVertex>, Option<[u32; 4]>, BlendKind),
    Image {
        image: Arc<ImageData>,
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        tint: [f32; 4],
        blend: BlendKind,
        minify: bool,
        scissor: Option<[u32; 4]>,
    },
    Group {
        cmds: Vec<Cmd>,
        children: Option<Vec<Vec<Cmd>>>,
        isolated: bool,
        alpha: f32,
        blend: BlendMode,
        scissor: Option<[u32; 4]>,
    },
    GlyphBitmap {
        mask: Arc<[u8]>,
        width: u32,
        height: u32,
        device: [f32; 2],
        tint: [f32; 4],
        blend: BlendKind,
        scissor: Option<[u32; 4]>,
    },
    TilingPattern {
        pattern: Arc<torcular_display::TilingPatternData>,
        bbox: Rect,
        tint: Option<[f32; 4]>,
        transform: Affine,
        alpha: f32,
        scissor: Option<[u32; 4]>,
    },
    Shading {
        shading: Arc<ShadingData>,
        bbox: Rect,
        transform: Affine,
        alpha: f32,
        flip_y: bool,
        scissor: Option<[u32; 4]>,
    },
    StencilMask {
        mask: Arc<ImageData>,
        corners: [[f32; 2]; 4],
        alpha: f32,
        ops: Vec<Cmd>,
        scissor: Option<[u32; 4]>,
    },
    SoftMask {
        mask: Vec<Cmd>,
        ops: Vec<Cmd>,
        luminance: bool,
        blend: BlendMode,
        backdrop: Option<[f32; 4]>,
        scissor: Option<[u32; 4]>,
    },
}

/// Commands with images uploaded and groups rendered offscreen.
enum Prepared {
    Solid(Vec<SolidVertex>, Option<[u32; 4]>, BlendKind),
    Texture {
        texture: wgpu::Texture,
        sampler: wgpu::Sampler,
        tint: [f32; 4],
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        blend: BlendKind,
        scissor: Option<[u32; 4]>,
    },
    Masked {
        content: wgpu::Texture,
        mask: wgpu::Texture,
        luminance: bool,
        scissor: Option<[u32; 4]>,
    },
    Blend {
        texture: wgpu::Texture,
        mode: u32,
        alpha: f32,
        scissor: Option<[u32; 4]>,
    },
    Knockout {
        children: Vec<Vec<Prepared>>,
        alpha: f32,
        mode: u32,
        scissor: Option<[u32; 4]>,
    },
}

/// What a render pass clears its target to before drawing.
#[derive(Clone, Copy)]
enum Clear {
    Paper,
    Transparent,
    Load,
    Colour([f64; 4]),
}

struct Collector {
    width: u32,
    height: u32,
    transform: Affine,
    warnings: Vec<String>,
    cmds: Vec<Cmd>,
    pending: Vec<SolidVertex>,
    pending_scissor: Option<[u32; 4]>,
    pending_blend: BlendKind,
    current_blend: BlendKind,
    scissor: Option<[u32; 4]>,
    glyph_run: Option<u32>,
    glyph_paths: Vec<GlyphPath>,
    planes: Vec<[f32; 4]>,
    plane_base: usize,
    allow_convex: bool,
}

struct GlyphPath {
    segments: Vec<PathSegment>,
    fill: Option<[f32; 4]>,
    stroke: Option<[f32; 4]>,
    width: f32,
    style: Option<Arc<torcular_display::StrokeStyle>>,
    even_odd: bool,
    blend: BlendKind,
    snap: GlyphSnap,
}

/// Device-pixel shifts for one run, following pdfium's AdjustGlyphSpace the
/// same way the CPU rasteriser does.
fn glyph_shifts(snaps: &[GlyphSnap], transform: Affine) -> Vec<(f32, f32)> {
    let mut shifts = vec![(0.0, 0.0); snaps.len()];
    if snaps.is_empty() {
        return shifts;
    }
    if snaps[0].size * transform.sx > 50.0 {
        return shifts;
    }
    let device: Vec<(f32, f32)> = snaps
        .iter()
        .map(|snap| transform.map(snap.origin.x as f32 / 1.0e6, snap.origin.y as f32 / 1.0e6))
        .collect();
    let mut snapped: Vec<(i32, i32)> = device
        .iter()
        .map(|point| (point.0.round() as i32, point.1.round() as i32))
        .collect();
    let vertical = snapped.last().map(|last| last.0) == snapped.first().map(|first| first.0);
    let same_row = snapped.last().map(|last| last.1) == snapped.first().map(|first| first.1);
    if vertical || same_row {
        for index in (2..snaps.len()).rev() {
            let (next, current) = (snapped[index], snapped[index - 1]);
            let (next_int, current_int) = if vertical {
                (next.1, current.1)
            } else {
                (next.0, current.0)
            };
            let (next_f, current_f) = if vertical {
                (device[index].1, device[index - 1].1)
            } else {
                (device[index].0, device[index - 1].0)
            };
            let space = next_int - current_int;
            let error = (next_f - current_f).abs() - (space as f32).abs();
            if error > 0.5 {
                let adjust = if space > 0 { -1 } else { 1 };
                if vertical {
                    snapped[index - 1].1 += adjust;
                } else {
                    snapped[index - 1].0 += adjust;
                }
            }
        }
    }
    for (index, shift) in shifts.iter_mut().enumerate() {
        *shift = (
            snapped[index].0 as f32 - device[index].0,
            snapped[index].1 as f32 - device[index].1,
        );
    }
    shifts
}

impl GpuRenderer {
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("torcular-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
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
        let fill_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("torcular-gpu-fill-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let solid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-solid-layout"),
            bind_group_layouts: &[&fill_layout],
            push_constant_ranges: &[],
        });
        let textured_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-textured-layout"),
            bind_group_layouts: &[&texture_layout],
            push_constant_ranges: &[],
        });
        let masked_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-masked-layout"),
            bind_group_layouts: &[&texture_layout, &texture_layout],
            push_constant_ranges: &[],
        });
        let mut solid = Vec::with_capacity(BlendKind::ALL.len());
        let mut textured = Vec::with_capacity(BlendKind::ALL.len());
        for kind in BlendKind::ALL {
            solid.push(create_solid_pipeline(
                &device,
                &shader,
                &solid_layout,
                kind.state(),
                SAMPLES,
            ));
            textured.push(create_textured_pipeline(
                &device,
                &shader,
                &textured_layout,
                kind.state(),
                SAMPLES,
            ));
        }
        let mut solid_single = Vec::with_capacity(BlendKind::ALL.len());
        let mut textured_single = Vec::with_capacity(BlendKind::ALL.len());
        for kind in BlendKind::ALL {
            solid_single.push(create_solid_pipeline(
                &device,
                &shader,
                &solid_layout,
                kind.state(),
                1,
            ));
            textured_single.push(create_textured_pipeline(
                &device,
                &shader,
                &textured_layout,
                kind.state(),
                1,
            ));
        }
        // Load passes (knockout compositing) cannot use a multisampled
        // attachment, so they draw with single-sample pipelines.
        let blend_params_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("torcular-gpu-blend-params"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let blend_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("torcular-gpu-blend-layout"),
            bind_group_layouts: &[&texture_layout, &texture_layout, &blend_params_layout],
            push_constant_ranges: &[],
        });
        let blend = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("torcular-gpu-blend"),
            layout: Some(&blend_layout),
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
                entry_point: Some("fs_blend"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::REPLACE),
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
        // /Interpolate false still area-averages when minifying (pdfium's
        // stretch engine); only magnification is nearest.
        let nearest_min_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("torcular-gpu-nearest-min"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("torcular-gpu-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let masked = create_masked_pipeline(&device, &shader, &masked_layout, SAMPLES);
        let masked_single = create_masked_pipeline(&device, &shader, &masked_layout, 1);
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
        // /Interpolate false still area-averages when minifying (pdfium's
        // stretch engine); only magnification is nearest.
        let nearest_min_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("torcular-gpu-nearest-min"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("torcular-gpu-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let masked = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("torcular-gpu-masked"),
            layout: Some(&masked_layout),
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
            multisample: wgpu::MultisampleState {
                count: SAMPLES,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_masked"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(BlendKind::Normal.state()),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        Some(Self {
            device,
            queue,
            solid,
            solid_single,
            fill_layout,
            fill_binding: std::cell::RefCell::new(None),
            textured,
            textured_single,
            masked,
            masked_single,
            blend,
            blend_params_layout,
            linear_sampler,
            nearest_sampler,
            nearest_min_sampler,
            repeat_sampler,
            texture_layout,
            max_texture: limits.max_texture_dimension_2d.min(16384),
            warnings: std::cell::RefCell::new(Vec::new()),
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
            pending_scissor: None,
            pending_blend: BlendKind::Normal,
            current_blend: BlendKind::Normal,
            scissor: None,
            glyph_run: None,
            glyph_paths: Vec::new(),
            planes: Vec::new(),
            plane_base: 0,
            allow_convex: true,
        };
        collector.emit(&list.ops);
        collector.flush();
        let mut warnings = collector.warnings;
        let cmds = collector.cmds;
        let planes = std::mem::take(&mut collector.planes);
        let plane_data = if planes.is_empty() {
            vec![[0.0f32, 0.0, 1.0e20, 0.0]]
        } else {
            planes
        };
        let fill_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-fill-planes"),
            size: (plane_data.len() * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&fill_buffer, 0, bytemuck::cast_slice(&plane_data));
        let fill_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("torcular-gpu-fill-group"),
            layout: &self.fill_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 7,
                resource: fill_buffer.as_entire_binding(),
            }],
        });
        *self.fill_binding.borrow_mut() = Some((fill_buffer, fill_group));

        let prepared = self.prepare(&cmds, width, height);
        for warning in self.warnings.borrow_mut().drain(..) {
            if !warnings.iter().any(|existing| existing == &warning) {
                warnings.push(warning);
            }
        }
        let target = self.create_target(width, height, false);
        // Like the CPU rasteriser, the page group starts from a transparent
        // backdrop: blend modes against bare paper apply against transparency
        // and the finished premultiplied page is flattened over white.
        self.draw(&target, &prepared, Clear::Transparent);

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
            for pixel in mapped[start..start + bytes_per_row as usize].chunks_exact(4) {
                let alpha = u32::from(pixel[3]);
                let backdrop = 255 - alpha;
                rgba.push((u32::from(pixel[0]) + backdrop).min(255) as u8);
                rgba.push((u32::from(pixel[1]) + backdrop).min(255) as u8);
                rgba.push((u32::from(pixel[2]) + backdrop).min(255) as u8);
                rgba.push(255);
            }
        }
        drop(mapped);
        readback.unmap();
        *self.fill_binding.borrow_mut() = None;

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
                Cmd::Solid(vertices, scissor, blend) => {
                    out.push(Prepared::Solid(vertices.clone(), *scissor, *blend))
                }
                Cmd::Image {
                    image,
                    corners,
                    uvs,
                    tint,
                    blend,
                    minify,
                    scissor,
                } => {
                    // An axis-aligned image that shrinks to whole device pixels
                    // is resampled to exactly that grid, like the stretch
                    // engine; anything else keeps the mip chain.
                    let to_device = |point: [f32; 2]| {
                        (
                            (point[0] + 1.0) * 0.5 * width as f32,
                            (1.0 - point[1]) * 0.5 * height as f32,
                        )
                    };
                    let d0 = to_device(corners[0]);
                    let d1 = to_device(corners[1]);
                    let d2 = to_device(corners[2]);
                    let d3 = to_device(corners[3]);
                    let aligned = (d0.1 - d1.1).abs() < 0.01
                        && (d2.1 - d3.1).abs() < 0.01
                        && (d0.0 - d2.0).abs() < 0.01
                        && (d1.0 - d3.0).abs() < 0.01;
                    let min_x = d0.0.min(d1.0).min(d2.0).min(d3.0);
                    let max_x = d0.0.max(d1.0).max(d2.0).max(d3.0);
                    let min_y = d0.1.min(d1.1).min(d2.1).min(d3.1);
                    let max_y = d0.1.max(d1.1).max(d2.1).max(d3.1);
                    let snap = |value: f32| {
                        let nearest = value.round();
                        if (value - nearest).abs() < 1.0e-3 {
                            nearest
                        } else {
                            value
                        }
                    };
                    let dest_left = snap(min_x).floor();
                    let dest_top = snap(min_y).floor();
                    let dest_w = (snap(max_x).ceil() - dest_left).max(1.0) as u32;
                    let dest_h = (snap(max_y).ceil() - dest_top).max(1.0) as u32;
                    let exact = aligned.then_some((dest_w, dest_h));
                    // pdfium stretches the base image and its /SMask
                    // independently to the integer outer rect and combines
                    // them at device resolution.  Do the same separate area
                    // resample when shrinking to the exact destination.
                    let separate_smask = image
                        .smask
                        .as_ref()
                        .filter(|_| !image.image_mask)
                        .and_then(|smask| {
                            let (dw, dh) = exact?;
                            let (base, bw, bh) = decode_rgba_base(image)?;
                            if dw >= bw && dh >= bh {
                                return None;
                            }
                            let alpha = mask_alpha(smask, smask.width, smask.height, false)?;
                            let interpolate = image.interpolate;
                            let base = stretch_rgba(&base, bw, bh, dw, dh, interpolate);
                            let mut mask_rgba = Vec::with_capacity(alpha.len() * 4);
                            for value in alpha {
                                mask_rgba.extend_from_slice(&[value, value, value, 255]);
                            }
                            let mask_rgba = stretch_rgba(
                                &mask_rgba,
                                smask.width,
                                smask.height,
                                dw,
                                dh,
                                interpolate,
                            );
                            let mut combined = Vec::with_capacity(base.len());
                            for (base_pixel, mask_pixel) in
                                base.chunks_exact(4).zip(mask_rgba.chunks_exact(4))
                            {
                                combined.extend_from_slice(&[
                                    base_pixel[0],
                                    base_pixel[1],
                                    base_pixel[2],
                                    mask_pixel[0],
                                ]);
                            }
                            Some((combined, dw, dh))
                        });
                    let Some((rgba, tex_width, tex_height)) =
                        separate_smask.or_else(|| decode_rgba(image))
                    else {
                        continue;
                    };
                    // A stencil is coverage, not a colour image: rasterise it
                    // straight onto the page grid so one filter produces the
                    // device pixels pdfium's stretch engine paints.
                    let stencil = (image.image_mask && aligned && max_x > min_x && max_y > min_y)
                        .then(|| {
                            let left = dest_left;
                            let top = dest_top;
                            let dw = dest_w;
                            let dh = dest_h;
                            let mut premultiplied = Vec::with_capacity(rgba.len());
                            for pixel in rgba.chunks_exact(4) {
                                let alpha = u32::from(pixel[3]);
                                premultiplied
                                    .push(((u32::from(pixel[0]) * alpha + 127) / 255) as u8);
                                premultiplied
                                    .push(((u32::from(pixel[1]) * alpha + 127) / 255) as u8);
                                premultiplied
                                    .push(((u32::from(pixel[2]) * alpha + 127) / 255) as u8);
                                premultiplied.push(pixel[3]);
                            }
                            // pdfium stretches into the integer outer rect
                            // with no phase: destination pixel d samples
                            // [d*scale, (d+1)*scale) of the source.
                            let data = resample_area(&premultiplied, tex_width, tex_height, dw, dh);
                            (self.upload_premultiplied(&data, dw, dh), left, top, dw, dh)
                        });
                    let texture = match &stencil {
                        Some((texture, ..)) => texture.clone(),
                        None => self.upload_image_sized(&rgba, tex_width, tex_height, exact),
                    };
                    // pdfium stretches an image onto a whole-pixel rect, so
                    // snap the quad to the same grid when it is axis-aligned.
                    let corners = if let Some((_, left, top, dw, dh)) = stencil.as_ref() {
                        let (left, top) = (*left, *top);
                        let (dw, dh) = (*dw as f32, *dh as f32);
                        let place = |corner: (f32, f32)| {
                            let x = if (corner.0 - left) <= (left + dw - corner.0) {
                                left
                            } else {
                                left + dw
                            };
                            let y = if (corner.1 - top) <= (top + dh - corner.1) {
                                top
                            } else {
                                top + dh
                            };
                            ndc(x, y, width, height)
                        };
                        [place(d0), place(d1), place(d2), place(d3)]
                    } else {
                        match exact {
                            Some((dw, dh)) => {
                                let left = dest_left;
                                let top = dest_top;
                                // Keep each corner's side so the texture keeps its
                                // orientation.
                                let place = |corner: (f32, f32)| {
                                    let x = if (corner.0 - min_x) <= (max_x - corner.0) {
                                        left
                                    } else {
                                        left + dw as f32
                                    };
                                    let y = if (corner.1 - min_y) <= (max_y - corner.1) {
                                        top
                                    } else {
                                        top + dh as f32
                                    };
                                    ndc(x, y, width, height)
                                };
                                [place(d0), place(d1), place(d2), place(d3)]
                            }
                            None => *corners,
                        }
                    };
                    let sampler = if image.image_mask {
                        self.linear_sampler.clone()
                    } else if exact.is_some() && !image.interpolate {
                        self.nearest_sampler.clone()
                    } else if image.interpolate {
                        self.linear_sampler.clone()
                    } else if *minify {
                        self.nearest_min_sampler.clone()
                    } else {
                        self.nearest_sampler.clone()
                    };
                    out.push(Prepared::Texture {
                        texture,
                        sampler,
                        tint: *tint,
                        corners,
                        uvs: *uvs,
                        blend: *blend,
                        scissor: *scissor,
                    });
                }
                Cmd::GlyphBitmap {
                    mask,
                    width: gw,
                    height: gh,
                    device,
                    tint,
                    blend,
                    scissor,
                } => {
                    let pixels = *gw as usize * *gh as usize;
                    let mut white = Vec::with_capacity(pixels * 4);
                    for value in mask.iter().take(pixels) {
                        white.extend_from_slice(&[255, 255, 255, *value]);
                    }
                    if white.len() < pixels * 4 {
                        continue;
                    }
                    let texture = self.upload_image(&white, *gw, *gh);
                    let (x0, y0) = (device[0], device[1]);
                    let (x1, y1) = (x0 + *gw as f32, y0 + *gh as f32);
                    out.push(Prepared::Texture {
                        texture,
                        sampler: self.nearest_sampler.clone(),
                        tint: *tint,
                        corners: [
                            ndc(x0, y0, width, height),
                            ndc(x1, y0, width, height),
                            ndc(x0, y1, width, height),
                            ndc(x1, y1, width, height),
                        ],
                        uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                        blend: *blend,
                        scissor: *scissor,
                    });
                }
                Cmd::TilingPattern {
                    pattern,
                    bbox,
                    tint,
                    transform,
                    alpha,
                    scissor,
                } => {
                    let m = pattern.matrix;
                    // Only axis-aligned steps can repeat through a texture
                    // sampler; anything else needs per-pixel evaluation.
                    if m[1].abs() > 1.0e-3 || m[2].abs() > 1.0e-3 {
                        self.warn("rotated tiling patterns are not rasterised");
                        continue;
                    }
                    let tw = (m[0] * pattern.x_step).abs();
                    let th = (m[3] * pattern.y_step).abs();
                    if tw < 1.0e-3 || th < 1.0e-3 {
                        continue;
                    }
                    let b = *bbox;
                    let (b_left, b_bottom) = (b.left as f32 / 1.0e6, b.bottom as f32 / 1.0e6);
                    let (b_right, b_top) = (b.right as f32 / 1.0e6, b.top as f32 / 1.0e6);
                    let single = tw >= b_right - b_left && th >= b_top - b_bottom;
                    let origin = (
                        m[0] * pattern.bbox[0] + m[2] * pattern.bbox[1] + m[4],
                        m[1] * pattern.bbox[0] + m[3] * pattern.bbox[1] + m[5],
                    );
                    // The cell is already in page space; once the step is at
                    // least the bbox the whole area is one tile, otherwise the
                    // tile texture repeats.
                    let (left, top, dw, dh) = if single {
                        let (x0, y0) = transform.map(b_left, b_bottom);
                        let (x1, y1) = transform.map(b_right, b_top);
                        (
                            x0.min(x1).floor(),
                            y0.min(y1).floor(),
                            (x0 - x1).abs().ceil().max(1.0) as u32,
                            (y0 - y1).abs().ceil().max(1.0) as u32,
                        )
                    } else {
                        let (ox, oy) = transform.map(origin.0, origin.1);
                        let (ex, ey) = transform.map(origin.0 + tw, origin.1 + th);
                        (
                            ox.min(ex).floor(),
                            oy.min(ey).floor(),
                            (ex - ox).abs().ceil().max(1.0) as u32,
                            (ey - oy).abs().ceil().max(1.0) as u32,
                        )
                    };
                    let mut cell = Collector {
                        width,
                        height,
                        transform: *transform,
                        warnings: Vec::new(),
                        cmds: Vec::new(),
                        pending: Vec::new(),
                        pending_scissor: None,
                        pending_blend: BlendKind::Normal,
                        current_blend: BlendKind::Normal,
                        scissor: None,
                        glyph_run: None,
                        glyph_paths: Vec::new(),
                        planes: Vec::new(),
                        plane_base: 0,
                        allow_convex: false,
                    };
                    cell.emit(&pattern.cell.ops);
                    cell.flush();
                    for warning in cell.warnings.drain(..) {
                        self.warn(&warning);
                    }
                    let cell_prepared = self.prepare(&cell.cmds, width, height);
                    let page = self.create_target(width, height, true);
                    self.draw(&page, &cell_prepared, Clear::Transparent);
                    let tile = self.create_target(dw, dh, true);
                    let sx = left.max(0.0) as u32;
                    let sy = top.max(0.0) as u32;
                    let sw = dw.min(width.saturating_sub(sx)).max(1);
                    let sh = dh.min(height.saturating_sub(sy)).max(1);
                    let mut encoder = self
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &page,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: sx, y: sy, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &tile,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: sw,
                            height: sh,
                            depth_or_array_layers: 1,
                        },
                    );
                    self.queue.submit(Some(encoder.finish()));
                    let corners_page = [
                        (b_left, b_bottom),
                        (b_right, b_bottom),
                        (b_left, b_top),
                        (b_right, b_top),
                    ];
                    let mut min_x = f32::INFINITY;
                    let mut min_y = f32::INFINITY;
                    let mut max_x = f32::NEG_INFINITY;
                    let mut max_y = f32::NEG_INFINITY;
                    for (x, y) in corners_page {
                        let (dx, dy) = transform.map(x, y);
                        min_x = min_x.min(dx);
                        min_y = min_y.min(dy);
                        max_x = max_x.max(dx);
                        max_y = max_y.max(dy);
                    }
                    let uv = |x: f32, y: f32| {
                        if single {
                            [(x - left) / dw as f32, (y - top) / dh as f32]
                        } else {
                            [(x - left) / dw as f32, (y - top) / dh as f32]
                        }
                    };
                    out.push(Prepared::Texture {
                        texture: tile,
                        sampler: self.repeat_sampler.clone(),
                        tint: match tint {
                            Some(colour) => premultiply(*colour),
                            None => [*alpha, *alpha, *alpha, *alpha],
                        },
                        corners: [
                            ndc(min_x, min_y, width, height),
                            ndc(max_x, min_y, width, height),
                            ndc(min_x, max_y, width, height),
                            ndc(max_x, max_y, width, height),
                        ],
                        uvs: [
                            uv(min_x, min_y),
                            uv(max_x, min_y),
                            uv(min_x, max_y),
                            uv(max_x, max_y),
                        ],
                        blend: BlendKind::Normal,
                        scissor: *scissor,
                    });
                }
                Cmd::Shading {
                    shading,
                    bbox,
                    transform,
                    alpha,
                    flip_y,
                    scissor,
                } => {
                    let Some((rgba, sw, sh, corners)) =
                        rasterise_shading(shading, *transform, *bbox, width, height)
                    else {
                        continue;
                    };
                    let texture = self.upload_image(&rgba, sw, sh);
                    out.push(Prepared::Texture {
                        texture,
                        sampler: self.linear_sampler.clone(),
                        tint: [*alpha, *alpha, *alpha, *alpha],
                        corners,
                        uvs: if *flip_y {
                            [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]]
                        } else {
                            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
                        },
                        blend: BlendKind::Normal,
                        scissor: *scissor,
                    });
                }
                Cmd::StencilMask {
                    mask,
                    corners,
                    alpha,
                    ops,
                    scissor,
                } => {
                    let Some(alpha_plane) = mask_alpha(mask, mask.width, mask.height, true) else {
                        continue;
                    };
                    let mut white = Vec::with_capacity(alpha_plane.len() * 4);
                    for value in &alpha_plane {
                        white.extend_from_slice(&[255, 255, 255, *value]);
                    }
                    let texture = self.upload_image(&white, mask.width, mask.height);
                    let page = self.create_target(width, height, true);
                    let sampler = if mask.interpolate {
                        self.linear_sampler.clone()
                    } else {
                        self.nearest_sampler.clone()
                    };
                    self.draw(
                        &page,
                        &[Prepared::Texture {
                            texture,
                            sampler,
                            tint: [*alpha, *alpha, *alpha, *alpha],
                            corners: *corners,
                            uvs: [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
                            blend: BlendKind::Normal,
                            scissor: None,
                        }],
                        Clear::Transparent,
                    );
                    let content_prepared = self.prepare(ops, width, height);
                    let content_texture = self.create_target(width, height, true);
                    self.draw(&content_texture, &content_prepared, Clear::Transparent);
                    out.push(Prepared::Masked {
                        content: content_texture,
                        mask: page,
                        luminance: false,
                        scissor: *scissor,
                    });
                }
                Cmd::SoftMask {
                    mask,
                    ops,
                    luminance,
                    blend,
                    backdrop,
                    scissor,
                } => {
                    let mask_prepared = self.prepare(mask, width, height);
                    let mask_texture = self.create_target(width, height, true);
                    // A luminosity mask measures luminance over its backdrop
                    // (opaque black by default); an alpha mask only needs the
                    // group's alpha, so it starts transparent.
                    let clear = if *luminance {
                        let colour = backdrop.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                        Clear::Colour([
                            f64::from(colour[0]),
                            f64::from(colour[1]),
                            f64::from(colour[2]),
                            1.0,
                        ])
                    } else {
                        Clear::Transparent
                    };
                    self.draw(&mask_texture, &mask_prepared, clear);
                    let content_prepared = self.prepare(ops, width, height);
                    let content_texture = self.create_target(width, height, true);
                    self.draw(&content_texture, &content_prepared, Clear::Transparent);
                    if *blend == BlendMode::Normal {
                        out.push(Prepared::Masked {
                            content: content_texture,
                            mask: mask_texture,
                            luminance: *luminance,
                            scissor: *scissor,
                        });
                    } else {
                        let masked = self.create_target(width, height, true);
                        self.draw(
                            &masked,
                            &[Prepared::Masked {
                                content: content_texture,
                                mask: mask_texture,
                                luminance: *luminance,
                                scissor: None,
                            }],
                            Clear::Transparent,
                        );
                        out.push(Prepared::Blend {
                            texture: masked,
                            mode: blend_code(*blend),
                            alpha: 1.0,
                            scissor: *scissor,
                        });
                    }
                }
                Cmd::Group {
                    cmds: inner,
                    children,
                    isolated,
                    alpha,
                    blend,
                    scissor,
                } => {
                    if let Some(children) = children {
                        if !*isolated {
                            // The group starts from the page backdrop, which
                            // only exists while drawing; hand the children to
                            // the renderer.
                            let prepared: Vec<Vec<Prepared>> = children
                                .iter()
                                .map(|child| self.prepare(child, width, height))
                                .collect();
                            out.push(Prepared::Knockout {
                                children: prepared,
                                alpha: *alpha,
                                mode: blend_code(*blend),
                                scissor: *scissor,
                            });
                            continue;
                        }
                    }
                    let texture = self.create_target(width, height, true);
                    if let Some(children) = children {
                        // Knockout: every child is composited over the
                        // group's initial (transparent) backdrop, so each
                        // one replaces the previous where it has coverage.
                        self.draw(&texture, &[], Clear::Transparent);
                        let corners = [
                            ndc(0.0, 0.0, width, height),
                            ndc(width as f32, 0.0, width, height),
                            ndc(0.0, height as f32, width, height),
                            ndc(width as f32, height as f32, width, height),
                        ];
                        for child in children {
                            let prepared = self.prepare(child, width, height);
                            let scratch = self.create_target(width, height, true);
                            self.draw(&scratch, &prepared, Clear::Transparent);
                            self.draw(
                                &texture,
                                &[Prepared::Texture {
                                    texture: scratch,
                                    sampler: self.linear_sampler.clone(),
                                    tint: [1.0, 1.0, 1.0, 1.0],
                                    corners,
                                    uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                                    blend: BlendKind::Normal,
                                    scissor: None,
                                }],
                                Clear::Load,
                            );
                        }
                    } else {
                        let prepared = self.prepare(inner, width, height);
                        self.draw(&texture, &prepared, Clear::Transparent);
                    }
                    if *blend == BlendMode::Normal {
                        let w = width as f32;
                        let h = height as f32;
                        out.push(Prepared::Texture {
                            texture,
                            sampler: self.linear_sampler.clone(),
                            tint: [*alpha, *alpha, *alpha, *alpha],
                            corners: [
                                ndc(0.0, 0.0, width, height),
                                ndc(w, 0.0, width, height),
                                ndc(0.0, h, width, height),
                                ndc(w, h, width, height),
                            ],
                            uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                            blend: BlendKind::Normal,
                            scissor: *scissor,
                        });
                    } else {
                        // Group composites need the backdrop behind the
                        // buffer, so they go through the blend shader.
                        out.push(Prepared::Blend {
                            texture,
                            mode: blend_code(*blend),
                            alpha: *alpha,
                            scissor: *scissor,
                        });
                    }
                }
            }
        }
        out
    }

    fn draw(&self, target: &wgpu::Texture, prepared: &[Prepared], clear: Clear) {
        if prepared
            .iter()
            .any(|item| matches!(item, Prepared::Blend { .. } | Prepared::Knockout { .. }))
        {
            self.draw_segmented(target, prepared, clear);
        } else {
            self.draw_simple(target, prepared, clear);
        }
    }

    /// Splits the command list at blend items so each one can read the
    /// backdrop the previous passes left behind.
    fn draw_segmented(&self, target: &wgpu::Texture, prepared: &[Prepared], clear: Clear) {
        let mut first = true;
        let mut index = 0;
        while index < prepared.len() {
            if first
                && matches!(
                    prepared[index],
                    Prepared::Blend { .. } | Prepared::Knockout { .. }
                )
            {
                // A blend/knockout item as the first command still needs the
                // page clear applied before its backdrop copy.
                self.draw_simple(target, &[], clear);
                first = false;
            }
            if matches!(prepared[index], Prepared::Blend { .. }) {
                self.draw_blend(target, &prepared[index]);
                first = false;
                index += 1;
                continue;
            }
            if let Prepared::Knockout {
                children,
                alpha,
                mode,
                scissor,
            } = &prepared[index]
            {
                self.draw_knockout(target, children, *alpha, *mode, *scissor);
                first = false;
                index += 1;
                continue;
            }
            let start = index;
            while index < prepared.len()
                && !matches!(
                    prepared[index],
                    Prepared::Blend { .. } | Prepared::Knockout { .. }
                )
            {
                index += 1;
            }
            let run = &prepared[start..index];
            let run_clear = if first { clear } else { Clear::Load };
            self.draw_simple(target, run, run_clear);
            first = false;
        }
    }

    fn draw_blend(&self, target: &wgpu::Texture, item: &Prepared) {
        let Prepared::Blend {
            texture,
            mode,
            alpha,
            scissor,
        } = item
        else {
            return;
        };
        let size = target.size();
        let backdrop = self.create_target(size.width, size.height, true);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &backdrop,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        let params = [*mode, 0u32, 0u32, 0u32];
        let uniforms = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-blend-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniforms, 0, bytemuck::cast_slice(&params));
        let backdrop_view = backdrop.create_view(&wgpu::TextureViewDescriptor::default());
        let source_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let backdrop_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("torcular-gpu-backdrop"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&backdrop_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        let source_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("torcular-gpu-source"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        let params_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("torcular-gpu-blend-uniforms"),
            layout: &self.blend_params_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let corners = [
            ndc(0.0, 0.0, size.width, size.height),
            ndc(size.width as f32, 0.0, size.width, size.height),
            ndc(0.0, size.height as f32, size.width, size.height),
            ndc(
                size.width as f32,
                size.height as f32,
                size.width,
                size.height,
            ),
        ];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let order = [0usize, 1, 2, 2, 1, 3];
        let vertices: Vec<TextureVertex> = order
            .iter()
            .map(|index| TextureVertex {
                position: corners[*index],
                uv: uvs[*index],
                tint: [1.0, 1.0, 1.0, *alpha],
            })
            .collect();
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("torcular-gpu-blend-vertices"),
            size: (vertices.len() * std::mem::size_of::<TextureVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&vertices));
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("torcular-gpu-blend-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            match scissor {
                Some([x, y, w, h]) if *w > 0 && *h > 0 => pass.set_scissor_rect(*x, *y, *w, *h),
                _ => pass.set_scissor_rect(0, 0, size.width, size.height),
            }
            pass.set_pipeline(&self.blend);
            pass.set_bind_group(0, &backdrop_group, &[]);
            pass.set_bind_group(1, &source_group, &[]);
            pass.set_bind_group(2, &params_group, &[]);
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..vertices.len() as u32, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    /// A non-isolated knockout group: the buffer starts as the page backdrop,
    /// and each child composites over that backdrop and replaces the buffer by
    /// its own coverage.
    fn draw_knockout(
        &self,
        target: &wgpu::Texture,
        children: &[Vec<Prepared>],
        alpha: f32,
        mode: u32,
        scissor: Option<[u32; 4]>,
    ) {
        let size = target.size();
        let (w, h) = (size.width, size.height);
        let backdrop = self.create_target(w, h, true);
        let group = self.create_target(w, h, true);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for destination in [&backdrop, &group] {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: target,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: destination,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.queue.submit(Some(encoder.finish()));
        // Every child blends against the *initial* backdrop and replaces the
        // group by its own coverage, which the child-over-transparent buffer
        // supplies as the mask.
        for child in children {
            let scratch = self.create_target(w, h, true);
            self.draw(&scratch, child, Clear::Transparent);
            let content = self.create_target(w, h, true);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &backdrop,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &content,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(Some(encoder.finish()));
            if mode == 0 {
                self.draw(&content, child, Clear::Load);
            } else {
                self.draw_blend(
                    &content,
                    &Prepared::Blend {
                        texture: scratch.clone(),
                        mode,
                        alpha: 1.0,
                        scissor: None,
                    },
                );
            }
            self.draw(
                &group,
                &[Prepared::Masked {
                    content,
                    mask: scratch,
                    luminance: false,
                    scissor: None,
                }],
                Clear::Load,
            );
        }
        let corners = [
            ndc(0.0, 0.0, w, h),
            ndc(w as f32, 0.0, w, h),
            ndc(0.0, h as f32, w, h),
            ndc(w as f32, h as f32, w, h),
        ];
        self.draw(
            target,
            &[Prepared::Texture {
                texture: group,
                sampler: self.linear_sampler.clone(),
                tint: [alpha, alpha, alpha, alpha],
                corners,
                uvs: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                blend: BlendKind::Normal,
                scissor,
            }],
            Clear::Load,
        );
    }

    fn draw_simple(&self, target: &wgpu::Texture, prepared: &[Prepared], clear: Clear) {
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let loading = matches!(clear, Clear::Load);
        let multisampled = (!loading).then(|| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("torcular-gpu-msaa"),
                size: target.size(),
                mip_level_count: 1,
                sample_count: SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        });
        let msaa_view = multisampled
            .as_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("torcular-gpu-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa_view.as_ref().unwrap_or(&view),
                    resolve_target: if loading { None } else { Some(&view) },
                    ops: wgpu::Operations {
                        load: match clear {
                            Clear::Load => wgpu::LoadOp::Load,
                            Clear::Paper => wgpu::LoadOp::Clear(wgpu::Color {
                                r: 1.0,
                                g: 1.0,
                                b: 1.0,
                                a: 1.0,
                            }),
                            Clear::Transparent => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            Clear::Colour([r, g, b, a]) => {
                                wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a })
                            }
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut current: Option<[u32; 4]> = None;
            for item in prepared {
                let scissor = match item {
                    Prepared::Solid(_, scissor, _) => *scissor,
                    Prepared::Texture { scissor, .. } => *scissor,
                    Prepared::Masked { scissor, .. } => *scissor,
                    Prepared::Blend { scissor, .. } => *scissor,
                    Prepared::Knockout { scissor, .. } => *scissor,
                };
                if scissor != current {
                    current = scissor;
                    match scissor {
                        Some([x, y, w, h]) if w > 0 && h > 0 => {
                            pass.set_scissor_rect(x, y, w, h);
                        }
                        _ => {
                            // Restore the full attachment.
                            let size = target.size();
                            pass.set_scissor_rect(0, 0, size.width, size.height);
                        }
                    }
                }
                if matches!(scissor, Some([_, _, 0, _])) || matches!(scissor, Some([_, _, _, 0])) {
                    continue;
                }
                match item {
                    Prepared::Solid(vertices, _, blend) => {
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
                        pass.set_pipeline(if loading {
                            &self.solid_single[blend.index()]
                        } else {
                            &self.solid[blend.index()]
                        });
                        if let Some((_, group)) = self.fill_binding.borrow().as_ref() {
                            pass.set_bind_group(0, group, &[]);
                        }
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..vertices.len() as u32, 0..1);
                    }
                    Prepared::Texture {
                        texture,
                        sampler,
                        tint,
                        corners,
                        uvs,
                        blend,
                        scissor: _,
                    } => {
                        let texture_view =
                            texture.create_view(&wgpu::TextureViewDescriptor::default());
                        let bind_group =
                            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
                        let tint = *tint;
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
                        pass.set_pipeline(if loading {
                            &self.textured_single[blend.index()]
                        } else {
                            &self.textured[blend.index()]
                        });
                        pass.set_bind_group(0, &bind_group, &[]);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..vertices.len() as u32, 0..1);
                    }
                    Prepared::Blend { .. } | Prepared::Knockout { .. } => {}
                    Prepared::Masked {
                        content,
                        mask,
                        luminance,
                        scissor: _,
                    } => {
                        let content_view =
                            content.create_view(&wgpu::TextureViewDescriptor::default());
                        let mask_view = mask.create_view(&wgpu::TextureViewDescriptor::default());
                        let content_group =
                            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("torcular-gpu-content"),
                                layout: &self.texture_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&content_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(
                                            &self.linear_sampler,
                                        ),
                                    },
                                ],
                            });
                        let mask_group =
                            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("torcular-gpu-mask"),
                                layout: &self.texture_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&mask_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(
                                            &self.linear_sampler,
                                        ),
                                    },
                                ],
                            });
                        let w = target.size().width as f32;
                        let h = target.size().height as f32;
                        let corners = [
                            ndc(0.0, 0.0, w as u32, h as u32),
                            ndc(w, 0.0, w as u32, h as u32),
                            ndc(0.0, h, w as u32, h as u32),
                            ndc(w, h, w as u32, h as u32),
                        ];
                        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
                        let sign = if *luminance { -1.0 } else { 1.0 };
                        let order = [0usize, 1, 2, 2, 1, 3];
                        let vertices: Vec<TextureVertex> = order
                            .iter()
                            .map(|index| TextureVertex {
                                position: corners[*index],
                                uv: uvs[*index],
                                tint: [1.0, 1.0, 1.0, sign],
                            })
                            .collect();
                        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("torcular-gpu-mask-vertices"),
                            size: (vertices.len() * std::mem::size_of::<TextureVertex>()) as u64,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        self.queue
                            .write_buffer(&buffer, 0, bytemuck::cast_slice(&vertices));
                        pass.set_pipeline(if loading {
                            &self.masked_single
                        } else {
                            &self.masked
                        });
                        pass.set_bind_group(0, &content_group, &[]);
                        pass.set_bind_group(1, &mask_group, &[]);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..vertices.len() as u32, 0..1);
                    }
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn warn(&self, message: &str) {
        let mut warnings = self.warnings.borrow_mut();
        if !warnings.iter().any(|existing| existing == message) {
            warnings.push(message.to_string());
        }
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
        self.upload_image_sized(rgba, width, height, None)
    }

    /// Uploads data that is already premultiplied, building the mip chain.
    fn upload_premultiplied(&self, data: &[u8], width: u32, height: u32) -> wgpu::Texture {
        self.write_texture(data, width.max(1), height.max(1))
    }

    /// The target is the device size the image will cover; when it is smaller
    /// than the source the samples are area-averaged to exactly that grid,
    /// which is what pdfium's stretch engine produces.
    fn upload_image_sized(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        target: Option<(u32, u32)>,
    ) -> wgpu::Texture {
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
        let (premultiplied, width, height) =
            shrink_to_fit(premultiplied, width.max(1), height.max(1), self.max_texture);
        let (premultiplied, width, height) = match target {
            Some((dw, dh)) if dw >= 1 && dh >= 1 && (dw < width || dh < height) => {
                let resampled = resample_area(&premultiplied, width, height, dw, dh);
                (resampled, dw, dh)
            }
            _ => (premultiplied, width, height),
        };
        self.write_texture(&premultiplied, width, height)
    }

    fn write_texture(&self, premultiplied: &[u8], width: u32, height: u32) -> wgpu::Texture {
        // Minification is area-averaged on the CPU, so ship a box-filtered mip
        // chain and let the sampler pick the level the way pdfium's stretch
        // engine would.
        let levels = mip_levels(width, height);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("torcular-gpu-image"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let (mut level_data, mut level_width, mut level_height) =
            (premultiplied.to_vec(), width, height);
        for level in 0..levels {
            // write_texture wants a 256-byte row alignment on some backends,
            // so stage into a padded buffer first.
            let row = level_width as usize * 4;
            let padded_row = row.div_ceil(256) * 256;
            let mut staged = vec![0u8; padded_row * level_height as usize];
            for y in 0..level_height as usize {
                staged[y * padded_row..y * padded_row + row]
                    .copy_from_slice(&level_data[y * row..(y + 1) * row]);
            }
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &staged,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row as u32),
                    rows_per_image: Some(level_height),
                },
                wgpu::Extent3d {
                    width: level_width,
                    height: level_height,
                    depth_or_array_layers: 1,
                },
            );
            if level + 1 < levels {
                (level_data, level_width, level_height) =
                    halve(&level_data, level_width, level_height);
            }
        }
        texture
    }
}

/// A path or image whose blend mode needs the backdrop shader.  Every
/// non-Normal mode goes through the shader because the page starts on a
/// transparent backdrop, where fixed-function Multiply/Screen/Darken/Lighten
/// rules do not match the PDF compositing formula.
fn shader_blend(op: &DrawOp) -> Option<BlendMode> {
    let mode = match op {
        DrawOp::Path { blend, .. }
        | DrawOp::GlyphPath { blend, .. }
        | DrawOp::Image { blend, .. } => *blend,
        _ => return None,
    };
    (mode != BlendMode::Normal).then_some(mode)
}

/// The same op with its blend reset, so a wrapper group can own the mode.
fn without_blend(op: &DrawOp) -> Option<DrawOp> {
    match op {
        DrawOp::Path { blend, .. } | DrawOp::GlyphPath { blend, .. } => {
            let mut copy = op.clone();
            match &mut copy {
                DrawOp::Path { blend: slot, .. } | DrawOp::GlyphPath { blend: slot, .. } => {
                    *slot = BlendMode::Normal;
                }
                _ => {}
            }
            let _ = blend;
            Some(copy)
        }
        DrawOp::Image { blend, .. } => {
            let mut copy = op.clone();
            if let DrawOp::Image { blend: slot, .. } = &mut copy {
                *slot = BlendMode::Normal;
            }
            let _ = blend;
            Some(copy)
        }
        _ => None,
    }
}

/// The shader's mode index for a blend mode (W3C order).
fn blend_code(mode: BlendMode) -> u32 {
    match mode {
        BlendMode::Normal => 0,
        BlendMode::Multiply => 1,
        BlendMode::Screen => 2,
        BlendMode::Overlay => 3,
        BlendMode::Darken => 4,
        BlendMode::Lighten => 5,
        BlendMode::ColorDodge => 6,
        BlendMode::ColorBurn => 7,
        BlendMode::HardLight => 8,
        BlendMode::SoftLight => 9,
        BlendMode::Difference => 10,
        BlendMode::Exclusion => 11,
        BlendMode::Hue => 12,
        BlendMode::Saturation => 13,
        BlendMode::Color => 14,
        BlendMode::Luminosity => 15,
    }
}

/// Device pixel to normalised device coordinates.
fn ndc(x: f32, y: f32, width: u32, height: u32) -> [f32; 2] {
    [x / width as f32 * 2.0 - 1.0, 1.0 - y / height as f32 * 2.0]
}

/// Antialiasing sample count for every offscreen pass.
const SAMPLES: u32 = 4;

/// Blend modes wgpu's fixed-function blend can express.  The rest are painted
/// as Normal with a warning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlendKind {
    Normal,
    Multiply,
    Screen,
    Darken,
    Lighten,
}

impl BlendKind {
    const ALL: [Self; 5] = [
        Self::Normal,
        Self::Multiply,
        Self::Screen,
        Self::Darken,
        Self::Lighten,
    ];

    fn index(self) -> usize {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Darken => 3,
            Self::Lighten => 4,
        }
    }

    fn of(mode: BlendMode) -> Option<Self> {
        match mode {
            BlendMode::Normal => Some(Self::Normal),
            BlendMode::Multiply => Some(Self::Multiply),
            BlendMode::Screen => Some(Self::Screen),
            BlendMode::Darken => Some(Self::Darken),
            BlendMode::Lighten => Some(Self::Lighten),
            _ => None,
        }
    }

    fn state(self) -> wgpu::BlendState {
        let premultiplied = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let (color, alpha) = match self {
            Self::Normal => (premultiplied, premultiplied),
            Self::Multiply => (
                wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Dst,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                premultiplied,
            ),
            Self::Screen => (
                wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::OneMinusDst,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                premultiplied,
            ),
            Self::Darken => (
                wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Min,
                },
                premultiplied,
            ),
            Self::Lighten => (
                wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Max,
                },
                premultiplied,
            ),
        };
        wgpu::BlendState { color, alpha }
    }
}

fn create_masked_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    samples: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("torcular-gpu-masked"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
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
        multisample: wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_masked"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(BlendKind::Normal.state()),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_solid_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    blend: wgpu::BlendState,
    samples: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("torcular-gpu-solid"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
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
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 24,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 40,
                        shader_location: 3,
                    },
                ],
            }],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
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
    })
}

fn create_textured_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    blend: wgpu::BlendState,
    samples: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("torcular-gpu-textured"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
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
        multisample: wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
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
    })
}

impl Collector {
    fn warn(&mut self, message: &str) {
        if !self.warnings.iter().any(|existing| existing == message) {
            self.warnings.push(message.to_string());
        }
    }

    fn flush_glyph_paths(&mut self) {
        self.glyph_run = None;
        if self.glyph_paths.is_empty() {
            return;
        }
        let paths = std::mem::take(&mut self.glyph_paths);
        let snaps: Vec<GlyphSnap> = paths.iter().map(|path| path.snap.clone()).collect();
        let shifts = glyph_shifts(&snaps, self.transform);
        let inverse = self.transform.invert();
        for (path, shift) in paths.into_iter().zip(shifts) {
            let (dx, dy) = match inverse {
                Some(inverse) => {
                    let moved = inverse.map(shift.0, shift.1);
                    let zero = inverse.map(0.0, 0.0);
                    (
                        ((moved.0 - zero.0) * 1.0e6).round() as i64,
                        ((moved.1 - zero.1) * 1.0e6).round() as i64,
                    )
                }
                None => (0, 0),
            };
            let segments: Vec<PathSegment> = path
                .segments
                .iter()
                .map(|segment| translate_segment(segment, dx, dy))
                .collect();
            self.current_blend = path.blend;
            if let Some(colour) = path.fill {
                self.fill_path(&segments, colour, path.even_odd);
            }
            if let Some(colour) = path.stroke {
                self.stroke_path(&segments, colour, path.width, path.style.as_deref());
            }
        }
    }

    fn flush(&mut self) {
        self.flush_glyph_paths();
        if self.pending.is_empty() {
            return;
        }
        let vertices = std::mem::take(&mut self.pending);
        self.cmds.push(Cmd::Solid(
            vertices,
            self.pending_scissor,
            self.pending_blend,
        ));
    }

    fn push_triangle(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), colour: [f32; 4]) {
        let map = |(x, y): (f32, f32)| self.transform.map(x, y);
        self.push_device_triangle(map(a), map(b), map(c), colour);
    }

    fn push_device_triangle(
        &mut self,
        a: (f32, f32),
        b: (f32, f32),
        c: (f32, f32),
        colour: [f32; 4],
    ) {
        if !self.pending.is_empty() && self.current_blend != self.pending_blend {
            self.flush();
        }
        for (dx, dy) in [a, b, c] {
            if self.pending.is_empty() {
                self.pending_scissor = self.scissor;
                self.pending_blend = self.current_blend;
            }
            self.pending.push(SolidVertex {
                position: ndc(dx, dy, self.width, self.height),
                colour: premultiply(colour),
                seg: [0.0; 4],
                clip: [0.0; 2],
            });
        }
    }

    fn emit(&mut self, ops: &[DrawOp]) {
        for op in ops {
            let same_run = match op {
                DrawOp::Path {
                    glyph: Some(snap), ..
                } => Some(snap.run) == self.glyph_run,
                DrawOp::GlyphPath { glyph: snap, .. } => Some(snap.run) == self.glyph_run,
                _ => false,
            };
            if !same_run {
                self.flush_glyph_paths();
            }
            // Blend modes the fixed-function pipelines cannot express go
            // through the backdrop shader as a one-child group.
            if let Some(mode) = shader_blend(op) {
                if let Some(inner_op) = without_blend(op) {
                    let mut inner = Collector {
                        width: self.width,
                        height: self.height,
                        transform: self.transform,
                        warnings: Vec::new(),
                        cmds: Vec::new(),
                        pending: Vec::new(),
                        pending_scissor: None,
                        pending_blend: BlendKind::Normal,
                        current_blend: BlendKind::Normal,
                        scissor: None,
                        glyph_run: None,
                        glyph_paths: Vec::new(),
                        planes: Vec::new(),
                        plane_base: self.plane_base + self.planes.len(),
                        allow_convex: self.allow_convex,
                    };
                    inner.emit(std::slice::from_ref(&inner_op));
                    inner.flush();
                    self.planes.extend(std::mem::take(&mut inner.planes));
                    for warning in inner.warnings.drain(..) {
                        self.warn(&warning);
                    }
                    self.flush();
                    let scissor = self.scissor;
                    self.cmds.push(Cmd::Group {
                        cmds: inner.cmds,
                        children: None,
                        isolated: true,
                        alpha: 1.0,
                        blend: mode,
                        scissor,
                    });
                    continue;
                }
            }
            match op {
                DrawOp::GlyphPath {
                    outline,
                    fill,
                    blend,
                    glyph: snap,
                    ..
                } => {
                    let origin = snap.origin;
                    let to_micro = |p: torcular_display::ClipPoint| torcular_layout::Point {
                        x: origin.x + (f64::from(p.x) * 1.0e6).round() as i64,
                        y: origin.y + (f64::from(p.y) * 1.0e6).round() as i64,
                    };
                    let segments: Vec<PathSegment> = outline
                        .segments
                        .iter()
                        .map(|segment| match segment {
                            torcular_display::PathSegment::MoveTo(p) => {
                                PathSegment::MoveTo(to_micro(*p))
                            }
                            torcular_display::PathSegment::LineTo(p) => {
                                PathSegment::LineTo(to_micro(*p))
                            }
                            torcular_display::PathSegment::CubicTo {
                                control1,
                                control2,
                                to,
                            } => PathSegment::CubicTo {
                                control1: to_micro(*control1),
                                control2: to_micro(*control2),
                                to: to_micro(*to),
                            },
                            torcular_display::PathSegment::Close => PathSegment::Close,
                        })
                        .collect();
                    let kind = BlendKind::of(*blend).unwrap_or(BlendKind::Normal);
                    if self.glyph_run != Some(snap.run) {
                        self.flush_glyph_paths();
                        self.glyph_run = Some(snap.run);
                    }
                    self.glyph_paths.push(GlyphPath {
                        segments,
                        fill: *fill,
                        stroke: None,
                        width: 0.0,
                        style: None,
                        even_odd: false,
                        blend: kind,
                        snap: snap.clone(),
                    });
                    continue;
                }
                DrawOp::Path {
                    segments,
                    fill,
                    stroke,
                    width,
                    stroke_style,
                    even_odd,
                    glyph,
                    rect_aa,
                    blend,
                    ..
                } => {
                    let kind = BlendKind::of(*blend).unwrap_or(BlendKind::Normal);
                    if let Some(snap) = glyph {
                        // Text paths carry the run's snapping data; hold them
                        // until the run ends so AdjustGlyphSpace can shift the
                        // whole run the way the CPU rasteriser does.
                        if self.glyph_run != Some(snap.run) {
                            self.flush_glyph_paths();
                            self.glyph_run = Some(snap.run);
                        }
                        self.glyph_paths.push(GlyphPath {
                            segments: segments.clone(),
                            fill: *fill,
                            stroke: stroke.as_deref().copied(),
                            width: *width,
                            style: stroke_style.clone(),
                            even_odd: *even_odd,
                            blend: kind,
                            snap: **snap,
                        });
                        continue;
                    }
                    match BlendKind::of(*blend) {
                        Some(kind) => self.current_blend = kind,
                        None => self.warn(
                            "blend modes other than Normal, Multiply, Screen, Darken and Lighten are painted as Normal",
                        ),
                    }
                    if let Some(colour) = fill {
                        if stroke.is_none() && !*rect_aa {
                            if let Some((left, top, right, bottom)) =
                                snapped_fill_rect(segments, self.transform)
                            {
                                self.fill_device_rect(left, top, right, bottom, *colour);
                                continue;
                            }
                        }
                        if !(self.allow_convex && self.convex_fill(segments, *colour)) {
                            self.fill_path(segments, *colour, *even_odd);
                        }
                    }
                    if let Some(colour) = stroke {
                        self.stroke_path(segments, **colour, *width, stroke_style.as_deref());
                    }
                }
                DrawOp::Glyph {
                    face,
                    face_index,
                    gid,
                    hinted,
                    mm_weight,
                    mm_width,
                    linear,
                    origin,
                    fill,
                    ..
                } => {
                    let mm = (*mm_weight > 0).then_some((*mm_weight, *mm_width));
                    self.glyph(
                        face.as_slice(),
                        *face_index,
                        *gid,
                        *hinted,
                        mm,
                        *linear,
                        *origin,
                        *fill,
                    );
                }
                DrawOp::GlyphRun { .. } => self.warn("GlyphRun ops are not rasterised"),
                DrawOp::Image {
                    image,
                    matrix,
                    alpha,
                    blend,
                    tint,
                    ..
                } => {
                    let kind = match BlendKind::of(*blend) {
                        Some(kind) => kind,
                        None => {
                            self.warn(
                                "blend modes other than Normal, Multiply, Screen, Darken and Lighten are painted as Normal",
                            );
                            BlendKind::Normal
                        }
                    };
                    self.flush();
                    let scissor = self.scissor;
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
                        uvs: [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
                        tint: if image.image_mask {
                            premultiply(tint.unwrap_or([0.0, 0.0, 0.0, 1.0]))
                        } else {
                            [*alpha, *alpha, *alpha, *alpha]
                        },
                        blend: kind,
                        // pdfium area-averages minification whether or not
                        // /Interpolate is set; magnification follows it.
                        minify: {
                            let device_width = m[0].abs() * image.width as f32 * self.transform.sx;
                            let device_height =
                                m[3].abs() * image.height as f32 * self.transform.sy;
                            let minified = device_width < image.width as f32
                                || device_height < image.height as f32;
                            // pdfium pre-downsamples large scans at decode time
                            // and samples nearest; small images go through the
                            // stretch engine's area averaging.
                            minified && image.width.max(image.height) <= 256
                        },
                        scissor,
                    });
                }
                DrawOp::TilingPattern {
                    bbox,
                    pattern,
                    tint,
                    alpha,
                    blend,
                    ..
                } => {
                    if *blend != BlendMode::Normal {
                        self.warn(
                            "tiling-pattern blend modes other than Normal are painted as Normal",
                        );
                    }
                    self.flush();
                    let scissor = self.scissor;
                    self.cmds.push(Cmd::TilingPattern {
                        pattern: Arc::clone(pattern),
                        bbox: *bbox,
                        tint: *tint,
                        transform: self.transform,
                        alpha: *alpha,
                        scissor,
                    });
                }
                DrawOp::Shading {
                    bbox,
                    shading,
                    alpha,
                    flip_y,
                    blend,
                    ..
                } => {
                    if *blend != BlendMode::Normal {
                        self.warn("shading blend modes other than Normal are painted as Normal");
                    }
                    self.flush();
                    let scissor = self.scissor;
                    self.cmds.push(Cmd::Shading {
                        shading: Arc::clone(shading),
                        bbox: *bbox,
                        transform: self.transform,
                        alpha: *alpha,
                        flip_y: *flip_y,
                        scissor,
                    });
                }
                DrawOp::Group {
                    alpha,
                    blend,
                    isolated,
                    knockout,
                    ops,
                    ..
                } => {
                    // Group blends run through the backdrop shader.
                    let kind = *blend;
                    let inner_cmds = self.emit_child_cmds(ops);
                    // Knockout groups composite each child over the group's
                    // initial backdrop; with an isolated buffer that means
                    // each child replaces the previous one where it covers.
                    let children = if *knockout {
                        Some(
                            ops.iter()
                                .map(|op| self.emit_child_cmds(std::slice::from_ref(op)))
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let _ = isolated;
                    self.flush();
                    let scissor = self.scissor;
                    self.cmds.push(Cmd::Group {
                        cmds: inner_cmds,
                        children,
                        isolated: *isolated,
                        alpha: *alpha,
                        blend: kind,
                        scissor,
                    });
                }
                DrawOp::CmykGroup { cmy, .. } => {
                    self.warn("CMYK groups are approximated by their CMY pass");
                    self.emit(cmy);
                }
                DrawOp::SoftMask {
                    mask,
                    luminance,
                    blend,
                    transfer,
                    backdrop,
                    ops,
                } => {
                    if transfer.is_some() {
                        self.warn("soft-mask transfer functions are ignored by the GPU backend");
                    }
                    let mut mask_build = Collector {
                        width: self.width,
                        height: self.height,
                        transform: self.transform,
                        warnings: Vec::new(),
                        cmds: Vec::new(),
                        pending: Vec::new(),
                        pending_scissor: None,
                        pending_blend: BlendKind::Normal,
                        current_blend: BlendKind::Normal,
                        scissor: None,
                        glyph_run: None,
                        glyph_paths: Vec::new(),
                        planes: Vec::new(),
                        plane_base: self.plane_base + self.planes.len(),
                        allow_convex: self.allow_convex,
                    };
                    mask_build.emit(&mask.ops);
                    mask_build.flush();
                    self.planes.extend(std::mem::take(&mut mask_build.planes));
                    for warning in mask_build.warnings.drain(..) {
                        self.warn(&warning);
                    }
                    let mut content = Collector {
                        width: self.width,
                        height: self.height,
                        transform: self.transform,
                        warnings: Vec::new(),
                        cmds: Vec::new(),
                        pending: Vec::new(),
                        pending_scissor: None,
                        pending_blend: BlendKind::Normal,
                        current_blend: BlendKind::Normal,
                        scissor: None,
                        glyph_run: None,
                        glyph_paths: Vec::new(),
                        planes: Vec::new(),
                        plane_base: self.plane_base + self.planes.len(),
                        allow_convex: self.allow_convex,
                    };
                    content.emit(ops);
                    content.flush();
                    self.planes.extend(std::mem::take(&mut content.planes));
                    for warning in content.warnings.drain(..) {
                        self.warn(&warning);
                    }
                    self.flush();
                    let scissor = self.scissor;
                    self.cmds.push(Cmd::SoftMask {
                        mask: mask_build.cmds,
                        ops: content.cmds,
                        luminance: *luminance,
                        blend: *blend,
                        backdrop: *backdrop,
                        scissor,
                    });
                }
                DrawOp::StencilMask {
                    mask,
                    matrix,
                    alpha,
                    blend,
                    ops,
                    ..
                } => {
                    if *blend != BlendMode::Normal {
                        self.warn(
                            "stencil-mask blend modes other than Normal are painted as Normal",
                        );
                    }
                    let mut content = Collector {
                        width: self.width,
                        height: self.height,
                        transform: self.transform,
                        warnings: Vec::new(),
                        cmds: Vec::new(),
                        pending: Vec::new(),
                        pending_scissor: None,
                        pending_blend: BlendKind::Normal,
                        current_blend: BlendKind::Normal,
                        scissor: None,
                        glyph_run: None,
                        glyph_paths: Vec::new(),
                        planes: Vec::new(),
                        plane_base: self.plane_base + self.planes.len(),
                        allow_convex: self.allow_convex,
                    };
                    content.emit(ops);
                    content.flush();
                    self.planes.extend(std::mem::take(&mut content.planes));
                    for warning in content.warnings.drain(..) {
                        self.warn(&warning);
                    }
                    self.flush();
                    let scissor = self.scissor;
                    let m = *matrix;
                    let corner = |u: f32, v: f32| {
                        let x = m[0] * u + m[2] * v + m[4];
                        let y = m[1] * u + m[3] * v + m[5];
                        let (dx, dy) = self.transform.map(x, y);
                        ndc(dx, dy, self.width, self.height)
                    };
                    self.cmds.push(Cmd::StencilMask {
                        mask: Arc::clone(mask),
                        corners: [
                            corner(0.0, 0.0),
                            corner(1.0, 0.0),
                            corner(0.0, 1.0),
                            corner(1.0, 1.0),
                        ],
                        alpha: *alpha,
                        ops: content.cmds,
                        scissor,
                    });
                }
                DrawOp::Clip {
                    bbox,
                    segments,
                    stroke,
                    ops,
                    ..
                } => {
                    if stroke.is_some() {
                        self.warn("stroke clips are approximated by their bounding box");
                    }
                    if !segments.is_empty() && !is_axis_aligned_rect(segments, *bbox) {
                        self.warn("non-rectangular clips are approximated by their bounding box");
                    }
                    let Some(rect) = self.clip_rect(*bbox) else {
                        continue;
                    };
                    let Some(clip) = intersect(rect, self.scissor) else {
                        continue;
                    };
                    self.flush();
                    let saved = self.scissor;
                    self.scissor = Some(clip);
                    self.emit(ops);
                    self.flush();
                    self.scissor = saved;
                }
            }
        }
    }

    /// The device-pixel rect a clip bbox covers, clamped to the page.
    fn clip_rect(&self, bbox: Rect) -> Option<[u32; 4]> {
        let corners = [
            (bbox.left as f32 / 1.0e6, bbox.bottom as f32 / 1.0e6),
            (bbox.right as f32 / 1.0e6, bbox.bottom as f32 / 1.0e6),
            (bbox.left as f32 / 1.0e6, bbox.top as f32 / 1.0e6),
            (bbox.right as f32 / 1.0e6, bbox.top as f32 / 1.0e6),
        ];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (x, y) in corners {
            let (dx, dy) = self.transform.map(x, y);
            min_x = min_x.min(dx);
            min_y = min_y.min(dy);
            max_x = max_x.max(dx);
            max_y = max_y.max(dy);
        }
        let left = min_x.floor().max(0.0) as u32;
        let top = min_y.floor().max(0.0) as u32;
        let right = max_x.ceil().min(self.width as f32) as u32;
        let bottom = max_y.ceil().min(self.height as f32) as u32;
        if right <= left || bottom <= top {
            return None;
        }
        Some([left, top, right - left, bottom - top])
    }

    fn fill_device_rect(&mut self, left: f32, top: f32, right: f32, bottom: f32, colour: [f32; 4]) {
        if right <= left || bottom <= top {
            return;
        }
        if !self.pending.is_empty() && self.current_blend != self.pending_blend {
            self.flush();
        }
        if self.pending.is_empty() {
            self.pending_scissor = self.scissor;
            self.pending_blend = self.current_blend;
        }
        let corners = [(left, top), (right, top), (left, bottom), (right, bottom)];
        for index in [0usize, 1, 2, 2, 1, 3] {
            let (x, y) = corners[index];
            self.pending.push(SolidVertex {
                position: ndc(x, y, self.width, self.height),
                colour: premultiply(colour),
                seg: [0.0; 4],
                clip: [0.0; 2],
            });
        }
    }

    fn emit_child_cmds(&mut self, ops: &[DrawOp]) -> Vec<Cmd> {
        let mut inner = Collector {
            width: self.width,
            height: self.height,
            transform: self.transform,
            warnings: Vec::new(),
            cmds: Vec::new(),
            pending: Vec::new(),
            pending_scissor: None,
            pending_blend: BlendKind::Normal,
            current_blend: BlendKind::Normal,
            scissor: None,
            glyph_run: None,
            glyph_paths: Vec::new(),
            planes: Vec::new(),
            plane_base: self.plane_base + self.planes.len(),
            allow_convex: self.allow_convex,
        };
        inner.emit(ops);
        inner.flush();
        self.planes.extend(std::mem::take(&mut inner.planes));
        for warning in inner.warnings.drain(..) {
            self.warn(&warning);
        }
        inner.cmds
    }

    fn convex_fill(&mut self, segments: &[PathSegment], colour: [f32; 4]) -> bool {
        const STRIDE: usize = 20;
        let mut verts: Vec<(f32, f32)> = Vec::new();
        for segment in segments {
            match segment {
                PathSegment::MoveTo(p) => {
                    if !verts.is_empty() {
                        return false;
                    }
                    let v = self.transform.map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6);
                    verts.push((v.0 as f32, v.1 as f32));
                }
                PathSegment::LineTo(p) => {
                    if verts.is_empty() {
                        return false;
                    }
                    let v = self.transform.map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6);
                    let v = (v.0 as f32, v.1 as f32);
                    let last = *verts.last().unwrap();
                    if (v.0 - last.0).abs() > 1e-6 || (v.1 - last.1).abs() > 1e-6 {
                        verts.push(v);
                    }
                }
                PathSegment::CubicTo { .. } => return false,
                PathSegment::Close => {}
            }
        }
        if verts.len() > 1 {
            let first = verts[0];
            let last = *verts.last().unwrap();
            if (first.0 - last.0).abs() <= 1e-6 && (first.1 - last.1).abs() <= 1e-6 {
                verts.pop();
            }
        }
        if verts.len() < 3 || verts.len() > STRIDE {
            return false;
        }
        let n = verts.len();
        let mut area = 0.0f64;
        for i in 0..n {
            let a = verts[i];
            let b = verts[(i + 1) % n];
            area += f64::from(a.0) * f64::from(b.1) - f64::from(b.0) * f64::from(a.1);
        }
        if area.abs() < 1e-6 {
            return false;
        }
        if area < 0.0 {
            verts.reverse();
        }
        for i in 0..n {
            let a = verts[i];
            let b = verts[(i + 1) % n];
            let c = verts[(i + 2) % n];
            let e1 = (b.0 - a.0, b.1 - a.1);
            let e2 = (c.0 - b.0, c.1 - b.1);
            let cross = e1.0 * e2.1 - e1.1 * e2.0;
            if cross < -1e-3 {
                return false;
            }
        }
        let id = self.plane_base + self.planes.len() / STRIDE;
        for i in 0..n {
            let a = verts[i];
            let b = verts[(i + 1) % n];
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-6 {
                return false;
            }
            let nx = dy / len;
            let ny = -dx / len;
            let d = nx * a.0 + ny * a.1;
            self.planes.push([nx, ny, d, 0.0]);
        }
        for _ in n..STRIDE {
            self.planes.push([0.0, 0.0, 1.0e20, 0.0]);
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in &verts {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        let pad = 1.5f32;
        let corners = [
            (min_x - pad, min_y - pad),
            (max_x + pad, min_y - pad),
            (min_x - pad, max_y + pad),
            (max_x + pad, max_y + pad),
        ];
        if !self.pending.is_empty() && self.current_blend != self.pending_blend {
            self.flush();
        }
        if self.pending.is_empty() {
            self.pending_scissor = self.scissor;
            self.pending_blend = self.current_blend;
        }
        let premultiplied = premultiply(colour);
        for index in [0usize, 1, 2, 2, 1, 3] {
            let (x, y) = corners[index];
            self.pending.push(SolidVertex {
                position: ndc(x, y, self.width, self.height),
                colour: premultiplied,
                seg: [0.0; 4],
                clip: [-(id as f32 + 1.0), 0.0],
            });
        }
        true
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

    fn stroke_hairline(
        &mut self,
        segments: &[PathSegment],
        colour: [f32; 4],
        coverage: f32,
        _style: Option<&torcular_display::StrokeStyle>,
    ) {
        if coverage <= 0.0 {
            return;
        }
        let scale = (coverage * 256.0) as i32;
        let factor = ((255 * scale) >> 8) as f32 / 255.0;
        if factor <= 0.0 {
            return;
        }
        let colour = [colour[0], colour[1], colour[2], colour[3] * factor];
        let mut current: Vec<(f32, f32)> = Vec::new();
        let mut start: Option<(f32, f32)> = None;
        let mut flush = |points: &mut Vec<(f32, f32)>, owner: &mut Self, colour: [f32; 4]| {
            for window in points.windows(2) {
                owner.push_hairline_segment(window[0], window[1], colour);
            }
            points.clear();
        };
        for segment in segments {
            match segment {
                PathSegment::MoveTo(p) => {
                    flush(&mut current, self, colour);
                    let pt = self.transform.map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6);
                    start = Some(pt);
                    current.push(pt);
                }
                PathSegment::LineTo(p) => {
                    let pt = self.transform.map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6);
                    current.push(pt);
                }
                PathSegment::CubicTo {
                    control1,
                    control2,
                    to,
                } => {
                    let p0 = *current.last().unwrap_or(&(0.0, 0.0));
                    let c1 = self
                        .transform
                        .map(control1.x as f32 / 1.0e6, control1.y as f32 / 1.0e6);
                    let c2 = self
                        .transform
                        .map(control2.x as f32 / 1.0e6, control2.y as f32 / 1.0e6);
                    let p3 = self.transform.map(to.x as f32 / 1.0e6, to.y as f32 / 1.0e6);
                    for step in 1..=24 {
                        let t = step as f32 / 24.0;
                        let mt = 1.0 - t;
                        let x = mt * mt * mt * p0.0
                            + 3.0 * mt * mt * t * c1.0
                            + 3.0 * mt * t * t * c2.0
                            + t * t * t * p3.0;
                        let y = mt * mt * mt * p0.1
                            + 3.0 * mt * mt * t * c1.1
                            + 3.0 * mt * t * t * c2.1
                            + t * t * t * p3.1;
                        current.push((x, y));
                    }
                }
                PathSegment::Close => {
                    if let Some(first) = start {
                        current.push(first);
                        flush(&mut current, self, colour);
                        start = None;
                    }
                }
            }
        }
        flush(&mut current, self, colour);
    }

    fn push_hairline_segment(&mut self, a: (f32, f32), b: (f32, f32), colour: [f32; 4]) {
        let Some((a, b)) = clip_hairline_segment(a, b, self.width as f32, self.height as f32)
        else {
            return;
        };
        let x0 = (a.0 * 64.0) as i32;
        let y0 = (a.1 * 64.0) as i32;
        let x1 = (b.0 * 64.0) as i32;
        let y1 = (b.1 * 64.0) as i32;
        let mut pieces = Vec::new();
        split_hairline(x0, y0, x1, y1, &mut pieces);
        for [x0, y0, x1, y1] in pieces {
            self.push_hairline_piece(x0, y0, x1, y1, colour);
        }
    }

    fn push_hairline_piece(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, colour: [f32; 4]) {
        let a = (x0 as f32 / 64.0, y0 as f32 / 64.0);
        let b = (x1 as f32 / 64.0, y1 as f32 / 64.0);
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            return;
        }
        if !self.pending.is_empty() && self.current_blend != self.pending_blend {
            self.flush();
        }
        if self.pending.is_empty() {
            self.pending_scissor = self.scissor;
            self.pending_blend = self.current_blend;
        }
        let t = (dx / len, dy / len);
        let n = (-t.1, t.0);
        let ext = 2.5f32;
        let a0 = (a.0 - t.0 * ext, a.1 - t.1 * ext);
        let b0 = (b.0 + t.0 * ext, b.1 + t.1 * ext);
        let corners = [
            (a0.0 - n.0 * ext, a0.1 - n.1 * ext),
            (a0.0 + n.0 * ext, a0.1 + n.1 * ext),
            (b0.0 + n.0 * ext, b0.1 + n.1 * ext),
            (b0.0 - n.0 * ext, b0.1 - n.1 * ext),
        ];
        let premultiplied = premultiply(colour);
        for index in [0usize, 1, 2, 0, 2, 3] {
            let (x, y) = corners[index];
            self.pending.push(SolidVertex {
                position: ndc(x, y, self.width, self.height),
                colour: premultiplied,
                seg: [x0 as f32, y0 as f32, x1 as f32, y1 as f32],
                clip: [self.width as f32, self.height as f32],
            });
        }
    }

    fn stroke_path(
        &mut self,
        segments: &[PathSegment],
        colour: [f32; 4],
        width: f32,
        style: Option<&torcular_display::StrokeStyle>,
    ) {
        let dashed = style.filter(|style| !style.dash.is_empty());
        let fast_len = |dx: f32, dy: f32| {
            let x = dx.abs();
            let y = dy.abs();
            if x < y {
                y + x * 0.5
            } else {
                x + y * 0.5
            }
        };
        let len0 = fast_len(self.transform.sx * width, self.transform.ky * width);
        let len1 = fast_len(self.transform.kx * width, self.transform.sy * width);
        if width >= 0.0 && dashed.is_none() && len0 <= 1.0 && len1 <= 1.0 {
            let coverage = if width == 0.0 {
                1.0
            } else {
                (len0 + len1) * 0.5
            };
            self.stroke_hairline(segments, colour, coverage, style);
            return;
        }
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
        }
        let dashed;
        let path: &LyonPath = if let Some(style) = style.filter(|style| !style.dash.is_empty()) {
            dashed = dashed_path(segments, &style.dash, style.dash_offset);
            &dashed
        } else {
            &path
        };
        let mut tessellator = StrokeTessellator::new();
        let mut geometry: VertexBuffers<lyon::math::Point, u32> = VertexBuffers::new();
        if tessellator
            .tessellate_path(
                path,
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
        hinted: bool,
        mm: Option<(i32, f64)>,
        linear: [f32; 4],
        mut origin: torcular_layout::Point,
        colour: [f32; 4],
    ) {
        // pdfium's AdjustGlyphSpace puts a glyph origin on the device grid;
        // round it the same way so the tessellated outline sits on the pixels
        // the CPU rasteriser would use.
        let (dx, dy) = self
            .transform
            .map(origin.x as f32 / 1.0e6, origin.y as f32 / 1.0e6);
        if let Some(inverse) = self.transform.invert() {
            let (rx, ry) = (dx.round(), dy.round());
            let (px, py) = inverse.map(rx, ry);
            origin.x = (px * 1.0e6).round() as i64;
            origin.y = (py * 1.0e6).round() as i64;
        }
        let mut pen = OutlineToPath {
            path: LyonPath::builder(),
            linear,
            origin,
            started: false,
        };
        // Glyph ops are pdfium's bitmap-glyph path (the interpreter only
        // emits them when FreeType text is enabled), so rasterise the same
        // FreeType bitmap the CPU uses.  skrifa outlines are the fallback.
        {
            let t = self.transform;
            let em = [
                f64::from(t.sx * linear[0] + t.kx * linear[1]),
                f64::from(t.ky * linear[0] + t.sy * linear[1]),
                f64::from(-(t.sx * linear[2] + t.kx * linear[3])),
                f64::from(-(t.ky * linear[2] + t.sy * linear[3])),
            ];
            let (px, py) = t.map(origin.x as f32 / 1.0e6, origin.y as f32 / 1.0e6);
            if let Some(bitmap) =
                torcular_freetype::glyph_bitmap_mm(face, face_index, gid, em, hinted, true, mm)
            {
                if bitmap.width > 0 && bitmap.rows > 0 {
                    self.flush();
                    let scissor = self.scissor;
                    // LCD bitmaps carry three subpixel columns; average them
                    // the way the CPU rasteriser does.
                    let (width, data) = if bitmap.lcd {
                        let pixels = (bitmap.width / 3) as usize;
                        // pdfium's DrawNormalTextHelper picks which subpixels
                        // feed each column from the fractional origin.
                        let phase = (((px * 3.0) as i32) % 3).max(0);
                        let mut mask = Vec::with_capacity(pixels * bitmap.rows as usize);
                        for row in 0..bitmap.rows as usize {
                            let base = row * bitmap.pitch as usize;
                            let byte = |offset: usize| u16::from(bitmap.data[offset]);
                            let average = |offset: usize| {
                                ((byte(offset) + byte(offset + 1) + byte(offset + 2)) / 3) as u8
                            };
                            for col in 0..pixels {
                                let o = base + col * 3;
                                let coverage = match phase {
                                    0 => average(o),
                                    1 => {
                                        if col == 0 {
                                            ((byte(o) + byte(o + 1)) / 3) as u8
                                        } else {
                                            average(o - 1)
                                        }
                                    }
                                    _ => {
                                        if col == 0 {
                                            (byte(o) / 3) as u8
                                        } else {
                                            average(o - 2)
                                        }
                                    }
                                };
                                mask.push(torcular_display::TEXT_GAMMA[usize::from(coverage)]);
                            }
                        }
                        (bitmap.width / 3, Arc::from(mask.as_slice()))
                    } else {
                        let mut mask = bitmap.data.clone();
                        for value in &mut mask {
                            *value = torcular_display::TEXT_GAMMA[usize::from(*value)];
                        }
                        (bitmap.width, Arc::from(mask.as_slice()))
                    };
                    self.cmds.push(Cmd::GlyphBitmap {
                        mask: data,
                        width,
                        height: bitmap.rows,
                        // FreeType's bitmap_top measures upward from the
                        // baseline, so it subtracts in device space; the CPU
                        // rounds the origin instead of flooring it.
                        device: [
                            px.floor() + bitmap.left as f32,
                            py.round() - bitmap.top as f32,
                        ],
                        tint: premultiply(colour),
                        blend: self.current_blend,
                        scissor,
                    });
                    return;
                }
            }
        }
        let settings = DrawSettings::unhinted(Size::new(1.0), LocationRef::default());
        let mut path = None;
        if let Ok(font) = FontRef::from_index(face, face_index) {
            if let Some(glyph) = font.outline_glyphs().get(GlyphId::new(gid)) {
                if glyph.draw(settings, &mut pen).is_ok() {
                    path = Some(pen.path.build());
                }
            }
        }
        // A bare Type 1 (/FontFile) or bare CFF program is not an sfnt, so
        // skrifa cannot open it; the translated page keeps such a source
        // face for verbatim runs.  FreeType supplies the same unhinted
        // outline the CPU rasteriser uses.
        #[cfg(not(target_arch = "wasm32"))]
        if path.is_none() {
            if let Some(events) = torcular_freetype::glyph_outline_events(face, gid, 1.0, false) {
                if !events.is_empty() {
                    let mut fallback = OutlineToPath {
                        path: LyonPath::builder(),
                        linear,
                        origin,
                        started: false,
                    };
                    fallback.push_outline_events(&events);
                    path = Some(fallback.path.build());
                }
            }
        }
        let Some(path) = path else {
            self.warn("a glyph has no outline");
            return;
        };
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

/// Largest side libjpeg decodes in one go; anything bigger is scaled down.
const JPEG_DECODE_MAX: u32 = 8192;

/// Exact area-weighted resample of a premultiplied image, matching the way
/// pdfium's stretch engine weights each destination pixel by the source
/// overlap it covers.
fn resample_area(rgba: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    resample_area_phase(rgba, sw, sh, dw, dh, 0.0, 0.0, dw, dh)
}

/// Area resample onto a page-aligned grid.  Tile pixel k starts at
/// (k - phase) in device pixels and covers one pixel; span is the device width
/// the source covers, so the weights follow the page grid rather than an
/// image-aligned one.
#[allow(clippy::too_many_arguments)]
/// pdfium `CStretchEngine::WeightTable` weights for one axis: area-average
/// when shrinking, nearest at the destination pixel centre when enlarging, or
/// two-tap bilinear when interpolation is requested.  16.16 fixed point with
/// pdfium's rounding-error carry so each row sums to exactly 1.0.
fn stretch_weights(dest_len: usize, src_len: usize, interpolate: bool) -> Vec<Vec<(usize, u32)>> {
    const ONE: i64 = 1 << 16;
    let scale = src_len as f64 / dest_len as f64;
    let mut table = Vec::with_capacity(dest_len);
    for dp in 0..dest_len {
        if scale < 1.0 {
            let pos = dp as f64 * scale + scale / 2.0;
            if interpolate {
                let src_start = ((pos - 0.5).floor().max(0.0) as usize).min(src_len - 1);
                let src_end = ((pos + 0.5).floor() as i64).clamp(0, src_len as i64 - 1) as usize;
                if src_start >= src_end {
                    table.push(vec![(src_start, ONE as u32)]);
                } else {
                    let second = ((pos - src_start as f64 - 0.5) * ONE as f64)
                        .round()
                        .clamp(0.0, ONE as f64) as u32;
                    table.push(vec![
                        (src_start, ONE as u32 - second),
                        (src_start + 1, second),
                    ]);
                }
                continue;
            }
            let pos = pos.floor();
            let pos = (pos.max(0.0) as usize).min(src_len - 1);
            table.push(vec![(pos, ONE as u32)]);
            continue;
        }
        let src_start = dp as f64 * scale;
        let start_i = (src_start.floor().max(0.0) as usize).min(src_len - 1);
        let end_i = ((src_start + scale).floor() as i64).clamp(0, src_len as i64 - 1) as usize;
        let mut weights: Vec<(usize, u32)> = Vec::new();
        if start_i > end_i {
            weights.push((start_i, ONE as u32));
            table.push(weights);
            continue;
        }
        let mut remaining = ONE;
        let mut rounding_error = 0.0f64;
        for j in start_i..end_i {
            let dest_start = j as f64 / scale;
            let dest_end = (j + 1) as f64 / scale;
            let (dest_start, dest_end) = (dest_start.min(dest_end), dest_start.max(dest_end));
            let area_start = dest_start.max(dp as f64);
            let area_end = dest_end.min((dp + 1) as f64);
            let weight = (area_end - area_start).max(0.0) + rounding_error;
            let fixed = (weight * ONE as f64).round() as i64;
            if fixed != 0 {
                weights.push((j, fixed as u32));
            }
            remaining -= fixed;
            rounding_error = weight - fixed as f64 / ONE as f64;
        }
        if remaining > 0 && remaining <= ONE {
            weights.push((end_i, remaining as u32));
        } else if let Some(last) = weights.last_mut() {
            last.1 = (last.1 as i64 + remaining).clamp(0, ONE) as u32;
        }
        table.push(weights);
    }
    table
}

/// pdfium's two-pass 16.16 fixed-point stretch over RGBA rows and columns.
fn stretch_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dest_w: u32,
    dest_h: u32,
    interpolate: bool,
) -> Vec<u8> {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        dest_w as usize,
        dest_h as usize,
    );
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Vec::new();
    }
    if sw == dw && sh == dh {
        return src[..sw * sh * 4].to_vec();
    }
    let weights_y = stretch_weights(dh, sh, interpolate);
    let weights_x = stretch_weights(dw, sw, interpolate);
    let row_bytes = sw * 4;
    let mut intermediate = vec![0u8; dh * row_bytes];
    for (dy, weights) in weights_y.iter().enumerate() {
        let out_row = &mut intermediate[dy * row_bytes..(dy + 1) * row_bytes];
        if weights.len() == 1 && weights[0].1 == 1 << 16 {
            let source_row = &src[weights[0].0 * row_bytes..(weights[0].0 + 1) * row_bytes];
            out_row.copy_from_slice(source_row);
            continue;
        }
        for (byte_index, dst) in out_row.iter_mut().enumerate() {
            let mut acc = 0u32;
            for &(sy, weight) in weights {
                acc += weight * u32::from(src[sy * row_bytes + byte_index]);
            }
            *dst = (acc >> 16) as u8;
        }
    }
    let mut out = vec![0u8; dw * dh * 4];
    let out_stride = dw * 4;
    for dy in 0..dh {
        let row = &intermediate[dy * row_bytes..(dy + 1) * row_bytes];
        let out_row = &mut out[dy * out_stride..(dy + 1) * out_stride];
        for (dx, weights) in weights_x.iter().enumerate() {
            let dst = &mut out_row[dx * 4..dx * 4 + 4];
            let mut acc = [0u32; 4];
            for &(sx, weight) in weights {
                let source = &row[sx * 4..sx * 4 + 4];
                for c in 0..4 {
                    acc[c] += weight * u32::from(source[c]);
                }
            }
            for c in 0..4 {
                dst[c] = (acc[c] >> 16) as u8;
            }
        }
    }
    out
}

fn resample_area_phase(
    rgba: &[u8],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    phase_x: f64,
    phase_y: f64,
    span_x: u32,
    span_y: u32,
) -> Vec<u8> {
    let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let (span_x, span_y) = (f64::from(span_x.max(1)), f64::from(span_y.max(1)));
    let mut out = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        let y0 = (dy as f64 - phase_y) * sh as f64 / span_y;
        let y1 = (dy as f64 + 1.0 - phase_y) * sh as f64 / span_y;
        let sy0 = y0.floor().max(0.0) as usize;
        let sy1 = (y1.ceil().max(0.0) as usize).min(sh);
        for dx in 0..dw {
            let x0 = (dx as f64 - phase_x) * sw as f64 / span_x;
            let x1 = (dx as f64 + 1.0 - phase_x) * sw as f64 / span_x;
            let sx0 = x0.floor().max(0.0) as usize;
            let sx1 = (x1.ceil().max(0.0) as usize).min(sw);
            let mut sum = [0.0f64; 4];
            let mut weight = 0.0f64;
            for sy in sy0..sy1 {
                let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                for sx in sx0..sx1 {
                    let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let w = wx * wy;
                    let offset = (sy * sw + sx) * 4;
                    for channel in 0..4 {
                        sum[channel] += w * f64::from(rgba[offset + channel]);
                    }
                    weight += w;
                }
            }
            let offset = (dy * dw + dx) * 4;
            for channel in 0..4 {
                out[offset + channel] = (sum[channel] / weight.max(1e-9)).round() as u8;
            }
        }
    }
    out
}

/// Number of mip levels down to 1x1, capped at 12.
fn mip_levels(width: u32, height: u32) -> u32 {
    let mut levels = 1;
    let mut size = width.max(height);
    while size > 1 && levels < 12 {
        size /= 2;
        levels += 1;
    }
    levels
}

/// Box-averages a premultiplied image to half its size.
fn halve(rgba: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let next_width = (width / 2).max(1);
    let next_height = (height / 2).max(1);
    let mut out = Vec::with_capacity((next_width * next_height * 4) as usize);
    for y in 0..next_height {
        for x in 0..next_width {
            let mut sum = [0u32; 4];
            let mut count = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sx = (x * 2 + dx).min(width - 1);
                    let sy = (y * 2 + dy).min(height - 1);
                    let offset = ((sy * width + sx) * 4) as usize;
                    for channel in 0..4 {
                        sum[channel] += u32::from(rgba[offset + channel]);
                    }
                    count += 1;
                }
            }
            for channel in &sum {
                out.push((channel / count) as u8);
            }
        }
    }
    (out, next_width, next_height)
}

/// Halves a premultiplied image until both sides fit the device limit.
fn shrink_to_fit(
    mut rgba: Vec<u8>,
    mut width: u32,
    mut height: u32,
    max: u32,
) -> (Vec<u8>, u32, u32) {
    while width > max || height > max {
        let next_width = (width / 2).max(1);
        let next_height = (height / 2).max(1);
        let mut next = Vec::with_capacity((next_width * next_height * 4) as usize);
        for y in 0..next_height {
            for x in 0..next_width {
                let x0 = (x * width / next_width).min(width - 1);
                let y0 = (y * height / next_height).min(height - 1);
                let offset = ((y0 * width + x0) * 4) as usize;
                next.extend_from_slice(&rgba[offset..offset + 4]);
            }
        }
        rgba = next;
        width = next_width;
        height = next_height;
    }
    (rgba, width, height)
}

/// Rasterises a shading into a device-sized texture.  Axial and radial
/// shadings are evaluated per pixel in shading space; a sampled (type 1 or
/// mesh) shading samples its pixels.
fn rasterise_shading(
    shading: &ShadingData,
    to_device: Affine,
    bbox: Rect,
    width: u32,
    height: u32,
) -> Option<(Vec<u8>, u32, u32, [[f32; 2]; 4])> {
    let corners = [
        (bbox.left as f32 / 1.0e6, bbox.bottom as f32 / 1.0e6),
        (bbox.right as f32 / 1.0e6, bbox.bottom as f32 / 1.0e6),
        (bbox.left as f32 / 1.0e6, bbox.top as f32 / 1.0e6),
        (bbox.right as f32 / 1.0e6, bbox.top as f32 / 1.0e6),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in corners {
        let (dx, dy) = to_device.map(x, y);
        min_x = min_x.min(dx);
        min_y = min_y.min(dy);
        max_x = max_x.max(dx);
        max_y = max_y.max(dy);
    }
    let left = min_x.floor().max(0.0) as u32;
    let top = min_y.floor().max(0.0) as u32;
    let right = max_x.ceil().min(width as f32) as u32;
    let bottom = max_y.ceil().min(height as f32) as u32;
    if right <= left || bottom <= top {
        return None;
    }
    let (sw, sh) = (right - left, bottom - top);
    let device_from_page = to_device.invert()?;
    let page_from_shading = Affine::from_row(
        shading.matrix[0],
        shading.matrix[2],
        shading.matrix[1],
        shading.matrix[3],
        shading.matrix[4],
        shading.matrix[5],
    );
    let shading_from_page = page_from_shading.invert()?;
    let mut rgba = Vec::with_capacity((sw * sh * 4) as usize);
    for y in 0..sh {
        let device_y = (top + y) as f32 + 0.5;
        for x in 0..sw {
            let device_x = (left + x) as f32 + 0.5;
            let (px, py) = device_from_page.map(device_x, device_y);
            let (sx, sy) = shading_from_page.map(px, py);
            let colour = eval_shading(shading, sx, sy);
            let a = colour[3].clamp(0.0, 1.0);
            rgba.push((colour[0].clamp(0.0, 1.0) * a * 255.0).round() as u8);
            rgba.push((colour[1].clamp(0.0, 1.0) * a * 255.0).round() as u8);
            rgba.push((colour[2].clamp(0.0, 1.0) * a * 255.0).round() as u8);
            rgba.push((a * 255.0).round() as u8);
        }
    }
    let corners = [
        ndc(left as f32, top as f32, width, height),
        ndc(right as f32, top as f32, width, height),
        ndc(left as f32, bottom as f32, width, height),
        ndc(right as f32, bottom as f32, width, height),
    ];
    Some((rgba, sw, sh, corners))
}

fn ramp(stops: &[(f32, [f32; 4])], t: f32) -> [f32; 4] {
    if stops.is_empty() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for window in stops.windows(2) {
        let (t0, c0) = window[0];
        let (t1, c1) = window[1];
        if t <= t1 {
            let span = (t1 - t0).max(f32::EPSILON);
            let f = ((t - t0) / span).clamp(0.0, 1.0);
            return [
                c0[0] + (c1[0] - c0[0]) * f,
                c0[1] + (c1[1] - c0[1]) * f,
                c0[2] + (c1[2] - c0[2]) * f,
                c0[3] + (c1[3] - c0[3]) * f,
            ];
        }
    }
    stops[stops.len() - 1].1
}

fn eval_shading(shading: &ShadingData, x: f32, y: f32) -> [f32; 4] {
    let background = shading.background.unwrap_or([1.0, 1.0, 1.0, 1.0]);
    match &shading.kind {
        ShadingKind::Axial { start, end } => {
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let length = dx * dx + dy * dy;
            if length <= f32::EPSILON {
                return ramp(&shading.stops, 0.0);
            }
            let t = ((x - start[0]) * dx + (y - start[1]) * dy) / length;
            if (t < 0.0 && !shading.extend[0]) || (t > 1.0 && !shading.extend[1]) {
                return background;
            }
            ramp(&shading.stops, t.clamp(0.0, 1.0))
        }
        ShadingKind::Radial {
            start,
            start_radius,
            end,
            end_radius,
        } => {
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let a = dx * dx + dy * dy - (end_radius - start_radius).powi(2);
            let bx = x - start[0];
            let by = y - start[1];
            let b = 2.0 * (bx * dx + by * dy - start_radius * (end_radius - start_radius));
            let c = bx * bx + by * by - start_radius * start_radius;
            let mut roots = [0.0f32; 2];
            let mut count = 0;
            if a.abs() < 1.0e-6 {
                if b.abs() > 1.0e-6 {
                    roots[0] = -c / b;
                    count = 1;
                }
            } else {
                let disc = b * b - 4.0 * a * c;
                if disc < 0.0 {
                    return background;
                }
                let root = disc.sqrt();
                roots[0] = (-b + root) / (2.0 * a);
                roots[1] = (-b - root) / (2.0 * a);
                count = 2;
            }
            let t = (0..count)
                .map(|index| roots[index])
                .find(|t| *t >= 0.0 && *t <= 1.0)
                .or_else(|| (0..count).map(|index| roots[index]).find(|t| *t >= 0.0));
            let Some(t) = t else {
                return background;
            };
            if (t < 0.0 && !shading.extend[0]) || (t > 1.0 && !shading.extend[1]) {
                return background;
            }
            ramp(&shading.stops, t.clamp(0.0, 1.0))
        }
        ShadingKind::Sampled {
            bounds,
            width,
            height,
            pixels,
            bottom_up,
            ..
        } => {
            let left = bounds.left as f32 / 1.0e6;
            let right = bounds.right as f32 / 1.0e6;
            let bottom = bounds.bottom as f32 / 1.0e6;
            let top = bounds.top as f32 / 1.0e6;
            if right <= left || top <= bottom || *width == 0 || *height == 0 {
                return background;
            }
            let u = (x - left) / (right - left);
            let v = if *bottom_up {
                (y - bottom) / (top - bottom)
            } else {
                (top - y) / (top - bottom)
            };
            if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                return background;
            }
            let px = ((u * (*width as f32 - 1.0)).round() as usize).min(*width as usize - 1);
            let py = ((v * (*height as f32 - 1.0)).round() as usize).min(*height as usize - 1);
            let offset = (py * *width as usize + px) * 4;
            let Some(pixel) = pixels.get(offset..offset + 4) else {
                return background;
            };
            [
                f32::from(pixel[0]) / 255.0,
                f32::from(pixel[1]) / 255.0,
                f32::from(pixel[2]) / 255.0,
                f32::from(pixel[3]) / 255.0,
            ]
        }
    }
}

/// Intersects two device rects given as (x, y, width, height).
fn intersect(a: [u32; 4], b: Option<[u32; 4]>) -> Option<[u32; 4]> {
    let Some(b) = b else {
        return Some(a);
    };
    let left = a[0].max(b[0]);
    let top = a[1].max(b[1]);
    let right = (a[0] + a[2]).min(b[0] + b[2]);
    let bottom = (a[1] + a[3]).min(b[1] + b[3]);
    if right <= left || bottom <= top {
        return None;
    }
    Some([left, top, right - left, bottom - top])
}

/// A clip path that is exactly an axis-aligned rectangle in page space.
fn is_axis_aligned_rect(segments: &torcular_display::ClipPath, bbox: Rect) -> bool {
    let mut points = Vec::new();
    for segment in segments.iter() {
        match segment {
            PathSegment::MoveTo(p) | PathSegment::LineTo(p) => points.push((p.x, p.y)),
            PathSegment::Close => {}
            PathSegment::CubicTo { .. } => return false,
        }
    }
    if points.len() != 4 {
        return false;
    }
    let as_f32 = |value: i64| value as f32 / 1_000_000.0;
    let (left, right, bottom, top) = (
        as_f32(bbox.left),
        as_f32(bbox.right),
        as_f32(bbox.bottom),
        as_f32(bbox.top),
    );
    points
        .iter()
        .all(|(x, y)| (*x == left || *x == right) && (*y == bottom || *y == top))
}

fn translate_segment(segment: &PathSegment, dx: i64, dy: i64) -> PathSegment {
    let shift = |point: torcular_layout::Point| torcular_layout::Point {
        x: point.x + dx,
        y: point.y + dy,
    };
    match segment {
        PathSegment::MoveTo(point) => PathSegment::MoveTo(shift(*point)),
        PathSegment::LineTo(point) => PathSegment::LineTo(shift(*point)),
        PathSegment::CubicTo {
            control1,
            control2,
            to,
        } => PathSegment::CubicTo {
            control1: shift(*control1),
            control2: shift(*control2),
            to: shift(*to),
        },
        PathSegment::Close => PathSegment::Close,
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

/// Applies the image's `/ICCBased` profile the way CPU `decode_image_rgba`
/// does after decoding the device samples.  The GPU backend has no ink-group
/// or per-ExtGState intent override, so it uses the default intent/BPC policy.
fn apply_image_icc(image: &ImageData, rgba: &mut [u8]) {
    let Some(profile) = image.icc.as_deref() else {
        return;
    };
    if !matches!(
        profile,
        IccProfile::Rgb(_) | IccProfile::Gray(_) | IccProfile::CalRgb(_)
    ) {
        return;
    }
    for pixel in rgba.chunks_exact_mut(4) {
        let components = [
            f32::from(pixel[0]) / 255.0,
            f32::from(pixel[1]) / 255.0,
            f32::from(pixel[2]) / 255.0,
        ];
        let rgb = match profile {
            IccProfile::Rgb(_) | IccProfile::Gray(_) => {
                profile.convert_components(&components, 0, Bpc::Default)
            }
            IccProfile::CalRgb(transform) => {
                let rgb = transform.apply(components);
                Some([rgb[0], rgb[1], rgb[2], 1.0])
            }
            _ => None,
        };
        if let Some(rgb) = rgb {
            pixel[0] = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            pixel[1] = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            pixel[2] = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

fn decode_rgba_base(image: &ImageData) -> Option<(Vec<u8>, u32, u32)> {
    if image.image_mask {
        return None;
    }
    let (mut rgba, width, height) = match &image.filter {
        ImageFilter::Dct => decode_jpeg(image)?,
        ImageFilter::Jpx => decode_jpx(image)?,
        ImageFilter::Raw => (samples_to_rgba(image)?, image.width, image.height),
        _ => return None,
    };
    apply_image_icc(image, &mut rgba);
    Some((rgba, width, height))
}

fn decode_rgba(image: &ImageData) -> Option<(Vec<u8>, u32, u32)> {
    if image.image_mask {
        let alpha = mask_alpha(image, image.width, image.height, true)?;
        let mut rgba = Vec::with_capacity(alpha.len() * 4);
        for value in alpha {
            // Premultiplied white: the tint supplies the paint colour.
            rgba.extend_from_slice(&[value, value, value, value]);
        }
        return Some((rgba, image.width, image.height));
    }
    let (mut rgba, width, height) = match &image.filter {
        ImageFilter::Dct => decode_jpeg(image)?,
        ImageFilter::Jpx => decode_jpx(image)?,
        ImageFilter::Raw => (samples_to_rgba(image)?, image.width, image.height),
        _ => return None,
    };
    apply_image_icc(image, &mut rgba);
    if let Some(smask) = &image.smask {
        let alpha = mask_alpha(smask, width, height, false)?;
        for (index, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            let value = alpha[index];
            pixel[3] = ((u32::from(pixel[3]) * u32::from(value) + 127) / 255) as u8;
        }
    }
    if let Some(stencil) = &image.mask_image {
        // The /Mask stencil paints where its sample is 0.
        let alpha = mask_alpha(stencil, width, height, true)?;
        for (index, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            let value = alpha[index];
            pixel[3] = ((u32::from(pixel[3]) * u32::from(value) + 127) / 255) as u8;
        }
    }
    Some((rgba, width, height))
}

/// Samples an /SMask as an 8-bit alpha plane, nearest-scaled to the base
/// image's pixel grid the way pdfium repeats the mask over the device rect.
fn mask_alpha(mask: &ImageData, width: u32, height: u32, invert: bool) -> Option<Vec<u8>> {
    if !matches!(mask.filter, ImageFilter::Raw) {
        return None;
    }
    let mw = mask.width as usize;
    let mh = mask.height as usize;
    if mw == 0 || mh == 0 || mask.data.is_empty() {
        return None;
    }
    let max = if mask.bits_per_component == 1 {
        1.0
    } else {
        255.0
    };
    let sample = |x: usize, y: usize| -> u8 {
        let raw = match mask.bits_per_component {
            8 => f32::from(mask.data.get(y * mw + x).copied().unwrap_or(0)),
            1 => {
                let bit = y * mw + x;
                let byte = mask.data.get(bit / 8).copied().unwrap_or(0);
                if byte & (0x80 >> (bit % 8)) != 0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        let unit = raw / max;
        // /Decode maps the raw sample before the stencil inversion.
        let fraction = match mask.decode.as_ref() {
            Some(decode) if decode.len() >= 2 => decode[0] + (decode[1] - decode[0]) * unit,
            _ => unit,
        };
        let value = if invert { 1.0 - fraction } else { fraction };
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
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

fn decode_jpeg(image: &ImageData) -> Option<(Vec<u8>, u32, u32)> {
    use jpeg_decoder::PixelFormat;
    let mut decoder = jpeg_decoder::Decoder::new(image.data.as_slice());
    // A 40000 px scan would be a multi-gigabyte RGBA buffer; let libjpeg
    // decode at 1/2..1/8 scale instead, the way pdfium downsamples at paint
    // time.
    decoder.read_info().ok()?;
    let info = decoder.info()?;
    let (mut width, mut height) = (u32::from(info.width), u32::from(info.height));
    if width.max(height) > JPEG_DECODE_MAX {
        for divisor in [2u32, 4, 8] {
            let sw = width.div_ceil(divisor);
            let sh = height.div_ceil(divisor);
            if sw.max(sh) <= JPEG_DECODE_MAX {
                decoder.scale(sw as u16, sh as u16).ok()?;
                break;
            }
        }
    }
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
            // Adobe CMYK JPEGs store inverted samples (APP14 transform 2);
            // the marker sits in the first APP14 segment.
            let adobe = image
                .data
                .get(..512)
                .map(|head| head.windows(5).any(|window| window == b"Adobe"))
                .unwrap_or(false);
            for chunk in pixels.chunks_exact(4) {
                let rgb = if adobe {
                    torcular_display::cmyk::to_rgb(
                        255 - chunk[0],
                        255 - chunk[1],
                        255 - chunk[2],
                        255 - chunk[3],
                    )
                } else {
                    torcular_display::cmyk::to_rgb(chunk[0], chunk[1], chunk[2], chunk[3])
                };
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        _ => return None,
    }
    Some((rgba, width as u32, height as u32))
}

fn decode_jpx(image: &ImageData) -> Option<(Vec<u8>, u32, u32)> {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let jpx = hayro_jpeg2000::Image::new(image.data.as_slice(), &settings).ok()?;
    let has_alpha = jpx.has_alpha();
    let (width, height) = (jpx.width(), jpx.height());
    let mut context = hayro_jpeg2000::DecoderContext::default();
    let decoded = jpx.decode(&mut context).ok()?;
    let channels = decoded.components().len();
    let samples = decoded.data_u8();
    if width == 0 || height == 0 || samples.len() < width as usize * height as usize * channels {
        return None;
    }
    let colour_channels = channels - usize::from(has_alpha);
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    if has_alpha {
        let pixels = width as usize * height as usize;
        for index in 0..pixels {
            let base = index * channels;
            let alpha = samples[base + colour_channels];
            let (r, g, b) = match colour_channels {
                1 => {
                    let v = samples[base];
                    (v, v, v)
                }
                3 => (samples[base], samples[base + 1], samples[base + 2]),
                _ => return None,
            };
            rgba.extend_from_slice(&[r, g, b, alpha]);
        }
        return Some((rgba, width, height));
    }
    match channels {
        1 => {
            for sample in &samples[..width as usize * height as usize] {
                rgba.extend_from_slice(&[*sample, *sample, *sample, 255]);
            }
        }
        3 => {
            for chunk in samples[..width as usize * height as usize * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
        }
        4 => {
            for chunk in samples[..width as usize * height as usize * 4].chunks_exact(4) {
                let rgb = torcular_display::cmyk::to_rgb(chunk[0], chunk[1], chunk[2], chunk[3]);
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        _ => return None,
    }
    Some((rgba, width, height))
}

fn samples_to_rgba(image: &ImageData) -> Option<Vec<u8>> {
    let width = image.width as usize;
    let height = image.height as usize;
    let data = image.data.as_slice();
    let bits = usize::from(image.bits_per_component);
    if width == 0 || height == 0 || bits == 0 || bits > 16 {
        return None;
    }
    let components = match image.color_space {
        ImageColorSpace::Gray => 1,
        ImageColorSpace::Rgb => 3,
        ImageColorSpace::Cmyk => 4,
        ImageColorSpace::Indexed => 1,
    };
    let pixels = width * height;
    let needed_bits = pixels * components * bits;
    if data.len() * 8 < needed_bits && bits != 8 {
        // Bit-packed rows are padded to a byte boundary at the end only.
    }
    if data.len() * 8 < needed_bits {
        return None;
    }
    let max = ((1u32 << bits) - 1) as f32;
    let raw_sample = |index: usize| -> u32 {
        let bit = index * bits;
        if bits == 8 {
            u32::from(data[bit / 8])
        } else if bits == 16 {
            u32::from(u16::from_be_bytes([data[bit / 8], data[bit / 8 + 1]]))
        } else {
            let byte = data[bit / 8];
            let shift = 8 - bits - (bit % 8);
            u32::from((byte >> shift) & ((1u32 << bits) - 1) as u8)
        }
    };
    // /Mask ranges are one min/max pair per colour component, in sample
    // space scaled to 0..=255 (the IR decodes them for the common 8-bit case).
    let keyed = |sample: &[f32]| -> bool {
        let Some(ranges) = &image.mask_ranges else {
            return false;
        };
        if ranges.len() < sample.len() * 2 {
            return false;
        }
        sample.iter().enumerate().all(|(index, value)| {
            let lo = ranges[index * 2] as f32;
            let hi = ranges[index * 2 + 1] as f32;
            let scaled = value * 255.0;
            scaled >= lo && scaled <= hi
        })
    };
    let mut out = Vec::with_capacity(pixels * 4);
    let decode = |sample: u32, component: usize| -> f32 {
        let unit = sample as f32 / max;
        match image.decode.as_ref() {
            Some(values) if values.len() >= (component + 1) * 2 => {
                let lo = values[component * 2];
                let hi = values[component * 2 + 1];
                (lo + (hi - lo) * unit).clamp(0.0, 1.0)
            }
            _ => unit,
        }
    };
    let palette = image.palette.as_ref();
    let mut samples = [0.0f32; 4];
    for pixel in 0..pixels {
        for component in 0..components {
            samples[component] = decode(raw_sample(pixel * components + component), component);
        }
        let alpha = if keyed(&samples[..components]) {
            0
        } else {
            255
        };
        let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        match image.color_space {
            ImageColorSpace::Gray => {
                let value = byte(samples[0]);
                out.extend_from_slice(&[value, value, value, alpha]);
            }
            ImageColorSpace::Rgb => {
                out.extend_from_slice(&[
                    byte(samples[0]),
                    byte(samples[1]),
                    byte(samples[2]),
                    alpha,
                ]);
            }
            ImageColorSpace::Cmyk => {
                let rgb = torcular_display::cmyk::to_rgb(
                    byte(samples[0]),
                    byte(samples[1]),
                    byte(samples[2]),
                    byte(samples[3]),
                );
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
            }
            ImageColorSpace::Indexed => {
                let palette = palette?;
                let entry = palette.get(usize::from(byte(samples[0])))?;
                out.extend_from_slice(&[entry[0], entry[1], entry[2], alpha]);
            }
        }
    }
    Some(out)
}

/// Flattens the path and walks it with a PDF dash pattern, emitting the "on"
/// intervals as separate subpaths for the stroke tessellator.
fn dashed_path(segments: &[PathSegment], dash: &[f32], offset: f32) -> LyonPath {
    let mut pattern: Vec<f32> = dash.iter().map(|length| length.max(0.0)).collect();
    if pattern.len() % 2 == 1 {
        let copy = pattern.clone();
        pattern.extend(copy);
    }
    let total: f32 = pattern.iter().sum();
    if total <= f32::EPSILON {
        return lyon_path(segments).unwrap_or_else(|| LyonPath::builder().build());
    }
    // Start mid-pattern for a positive dash offset.
    let mut phase = offset.rem_euclid(total);
    let mut index = 0usize;
    while phase >= pattern[index] {
        phase -= pattern[index];
        index = (index + 1) % pattern.len();
    }
    let mut remaining = pattern[index] - phase;
    let mut on = index % 2 == 0;
    let mut builder = LyonPath::builder();
    let mut pen = None;
    let mut open = false;
    let mut start = None;
    let mut walk = |points: &[(f32, f32)], builder: &mut lyon::path::path::Builder| {
        for window in points.windows(2) {
            let (mut x0, mut y0) = window[0];
            let (x1, y1) = window[1];
            let mut left = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
            while left > f32::EPSILON {
                let take = left.min(remaining.max(0.0));
                let t = if left > f32::EPSILON {
                    take / left
                } else {
                    0.0
                };
                let x2 = x0 + (x1 - x0) * t;
                let y2 = y0 + (y1 - y0) * t;
                if on && take > 0.0 {
                    if pen.is_none() {
                        builder.begin(lyon_point(x0, y0));
                        open = true;
                    }
                    builder.line_to(lyon_point(x2, y2));
                    pen = Some((x2, y2));
                }
                x0 = x2;
                y0 = y2;
                left -= take;
                remaining -= take;
                if remaining <= f32::EPSILON {
                    if open {
                        builder.end(false);
                        open = false;
                    }
                    pen = None;
                    index = (index + 1) % pattern.len();
                    remaining = pattern[index];
                    on = index % 2 == 0;
                    if remaining <= f32::EPSILON {
                        continue;
                    }
                }
            }
            if on && pen.is_none() {
                builder.begin(lyon_point(x0, y0));
                open = true;
                pen = Some((x0, y0));
            }
        }
    };
    let mut current: Vec<(f32, f32)> = Vec::new();
    let mut flush = |current: &mut Vec<(f32, f32)>, builder: &mut lyon::path::path::Builder| {
        if current.len() >= 2 {
            walk(current, builder);
        }
        current.clear();
    };
    for segment in segments {
        match segment {
            PathSegment::MoveTo(p) => {
                flush(&mut current, &mut builder);
                start = Some((p.x as f32 / 1.0e6, p.y as f32 / 1.0e6));
                current.push((p.x as f32 / 1.0e6, p.y as f32 / 1.0e6));
            }
            PathSegment::LineTo(p) => {
                current.push((p.x as f32 / 1.0e6, p.y as f32 / 1.0e6));
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                let p0 = *current.last().unwrap_or(&(0.0, 0.0));
                let c1 = (control1.x as f32 / 1.0e6, control1.y as f32 / 1.0e6);
                let c2 = (control2.x as f32 / 1.0e6, control2.y as f32 / 1.0e6);
                let p3 = (to.x as f32 / 1.0e6, to.y as f32 / 1.0e6);
                for step in 1..=24 {
                    let t = step as f32 / 24.0;
                    let mt = 1.0 - t;
                    let x = mt * mt * mt * p0.0
                        + 3.0 * mt * mt * t * c1.0
                        + 3.0 * mt * t * t * c2.0
                        + t * t * t * p3.0;
                    let y = mt * mt * mt * p0.1
                        + 3.0 * mt * mt * t * c1.1
                        + 3.0 * mt * t * t * c2.1
                        + t * t * t * p3.1;
                    current.push((x, y));
                }
            }
            PathSegment::Close => {
                if let Some(first) = start {
                    current.push(first);
                    flush(&mut current, &mut builder);
                    start = None;
                }
            }
        }
    }
    flush(&mut current, &mut builder);
    if open {
        builder.end(false);
    }
    builder.build()
}

/// Port of tiny-skia's `line_clipper::intersect` against the render target.
/// The CPU hairline rasteriser clips every segment to the pixmap rect before
/// converting to fixed point, which also keeps the (0, 0) clamp of its minor
/// blitters from painting segments that are off the top or left edge.
fn clip_hairline_segment(
    a: (f32, f32),
    b: (f32, f32),
    width: f32,
    height: f32,
) -> Option<((f32, f32), (f32, f32))> {
    let nearly_zero = |v: f32| v.abs() <= 1.0 / 4096.0;
    let sect_h = |src: [(f32, f32); 2], y: f32| -> f32 {
        let dy = src[1].1 - src[0].1;
        if nearly_zero(dy) {
            (src[0].0 + src[1].0) * 0.5
        } else {
            let x0 = f64::from(src[0].0);
            let y0 = f64::from(src[0].1);
            let x1 = f64::from(src[1].0);
            let y1 = f64::from(src[1].1);
            let result = x0 + (f64::from(y) - y0) * (x1 - x0) / (y1 - y0);
            let (lo, hi) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
            result.clamp(lo, hi) as f32
        }
    };
    let sect_v = |src: [(f32, f32); 2], x: f32| -> f32 {
        let dx = src[1].0 - src[0].0;
        if nearly_zero(dx) {
            (src[0].1 + src[1].1) * 0.5
        } else {
            let x0 = f64::from(src[0].0);
            let y0 = f64::from(src[0].1);
            let x1 = f64::from(src[1].0);
            let y1 = f64::from(src[1].1);
            let result = y0 + (f64::from(x) - x0) * (y1 - y0) / (x1 - x0);
            result as f32
        }
    };
    let pin = |value: f32, l0: f32, l1: f32| -> f32 {
        let (lo, hi) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
        value.clamp(lo, hi)
    };
    let (left, top, right, bottom) = (-1.0f32, -1.0f32, width + 1.0, height + 1.0);
    let src = [a, b];
    let mut tmp = src;
    let (i0, i1) = if a.1 < b.1 { (0, 1) } else { (1, 0) };
    if tmp[i0].1 < top {
        tmp[i0] = (sect_h(src, top), top);
    }
    if tmp[i1].1 > bottom {
        tmp[i1] = (sect_h(src, bottom), bottom);
    }
    let (i0, i1) = if tmp[0].0 < tmp[1].0 { (0, 1) } else { (1, 0) };
    if tmp[i1].0 <= left || tmp[i0].0 >= right {
        if tmp[0].0 != tmp[1].0 || tmp[0].0 < left || tmp[0].0 > right {
            return None;
        }
    }
    if tmp[i0].0 < left {
        tmp[i0] = (left, sect_v(src, left));
    }
    if tmp[i1].0 > right {
        tmp[i1] = (right, sect_v(src, right));
    }
    // tiny-skia's intersect writes back the clipped endpoints preserving the
    // original direction; tmp does that already.
    let _ = pin;
    Some((tmp[0], tmp[1]))
}

/// Mirrors tiny-skia's recursive split of long anti-hairlines (more than
/// 511 device pixels) at their fixed-point midpoint, so every emitted
/// piece goes through the same per-column arithmetic as the CPU rasteriser.
fn split_hairline(x0: i32, y0: i32, x1: i32, y1: i32, out: &mut Vec<[i32; 4]>) {
    if (x1 - x0).abs() > 32704 || (y1 - y0).abs() > 32704 {
        let hx = (x0 >> 1) + (x1 >> 1);
        let hy = (y0 >> 1) + (y1 >> 1);
        split_hairline(x0, y0, hx, hy, out);
        split_hairline(hx, hy, x1, y1, out);
        return;
    }
    out.push([x0, y0, x1, y1]);
}

/// Snaps a fill-only unstroked axis-aligned rectangle to whole device pixels,
/// porting the CPU rasteriser's pdfium `snapped_fill_rect` rule so subpixel
/// business rules and table borders stay one crisp pixel wide.
fn snapped_fill_rect(segments: &[PathSegment], transform: Affine) -> Option<(f32, f32, f32, f32)> {
    let device = |point: torcular_layout::Point| {
        transform.map(point.x as f32 / 1.0e6, point.y as f32 / 1.0e6)
    };
    let mut corners = [(0.0f32, 0.0f32); 5];
    let mut corner_count = 0usize;
    let mut closed = false;
    for (index, segment) in segments.iter().enumerate() {
        match segment {
            PathSegment::MoveTo(point) => {
                if index != 0 || corner_count >= corners.len() || closed {
                    return None;
                }
                corners[corner_count] = device(*point);
                corner_count += 1;
            }
            PathSegment::LineTo(point) => {
                if corner_count == 0 || corner_count >= corners.len() || closed {
                    return None;
                }
                corners[corner_count] = device(*point);
                corner_count += 1;
            }
            PathSegment::CubicTo { .. } => return None,
            PathSegment::Close => {
                if closed || corner_count == 0 {
                    return None;
                }
                closed = true;
            }
        }
    }
    if corner_count == 5 && corners[4] == corners[0] {
        corner_count = 4;
    }
    if corner_count != 4 {
        return None;
    }
    for index in 0..4 {
        let (ax, ay) = corners[index];
        let (bx, by) = corners[(index + 1) % 4];
        if ax != bx && ay != by {
            return None;
        }
    }
    if corners[0] == corners[2] || corners[1] == corners[3] {
        return None;
    }
    let x0 = corners[0].0.min(corners[2].0);
    let x1 = corners[0].0.max(corners[2].0);
    let y0 = corners[0].1.min(corners[2].1);
    let y1 = corners[0].1.max(corners[2].1);
    if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
        return None;
    }
    let mut left = x0.floor();
    let mut right = x1.ceil();
    let mut top = y0.floor();
    let mut bottom = y1.ceil();
    let width = (x1 - x0).ceil().max(1.0);
    let height = (y1 - y0).ceil().max(1.0);
    if right - left < width {
        right = left + width;
    }
    if bottom - top < height {
        bottom = top + height;
    }
    if right - left >= width + 1.0 {
        if x0 - left > right - x1 {
            left += 1.0;
        } else {
            right -= 1.0;
        }
    }
    if bottom - top >= height + 1.0 {
        if y0 - top > bottom - y1 {
            top += 1.0;
        } else {
            bottom -= 1.0;
        }
    }
    if [left, top, right, bottom]
        .iter()
        .any(|value| !value.is_finite())
        || right <= left
        || bottom <= top
    {
        return None;
    }
    Some((left, top, right, bottom))
}

fn lyon_path(segments: &[PathSegment]) -> Option<LyonPath> {
    lyon_path_with(segments, |x, y| (x, y))
}

fn lyon_path_device(segments: &[PathSegment], transform: Affine) -> Option<LyonPath> {
    lyon_path_with(segments, |x, y| transform.map(x, y))
}

fn lyon_path_with(
    segments: &[PathSegment],
    map: impl Fn(f32, f32) -> (f32, f32),
) -> Option<LyonPath> {
    if segments.is_empty() {
        return None;
    }
    let mut builder = LyonPath::builder();
    let mut open = false;
    for segment in segments {
        match segment {
            PathSegment::MoveTo(p) => {
                if open {
                    builder.end(false);
                }
                let (x, y) = map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6);
                builder.begin(lyon_point(x, y));
                open = true;
            }
            PathSegment::LineTo(p) => {
                let (x, y) = map(p.x as f32 / 1.0e6, p.y as f32 / 1.0e6);
                builder.line_to(lyon_point(x, y));
            }
            PathSegment::CubicTo {
                control1,
                control2,
                to,
            } => {
                let (c1x, c1y) = map(control1.x as f32 / 1.0e6, control1.y as f32 / 1.0e6);
                let (c2x, c2y) = map(control2.x as f32 / 1.0e6, control2.y as f32 / 1.0e6);
                let (tx, ty) = map(to.x as f32 / 1.0e6, to.y as f32 / 1.0e6);
                builder.cubic_bezier_to(
                    lyon_point(c1x, c1y),
                    lyon_point(c2x, c2y),
                    lyon_point(tx, ty),
                );
            }
            PathSegment::Close => {
                builder.close();
                open = false;
            }
        }
    }
    if open {
        builder.end(false);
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

    /// Feed a FreeType outline (em units, y-up) through the same
    /// linear+origin map skrifa outlines use.  FreeType emits no explicit
    /// close; a new contour starts at each MoveTo, so close the previous
    /// one there and at the end.
    #[cfg(not(target_arch = "wasm32"))]
    fn push_outline_events(&mut self, events: &[torcular_freetype::OutlineEvent]) {
        use torcular_freetype::OutlineEvent;
        let mut open = false;
        for event in events {
            match *event {
                OutlineEvent::MoveTo(x, y) => {
                    if open {
                        self.path.close();
                    }
                    self.path.begin(self.map(x as f32, y as f32));
                    open = true;
                }
                OutlineEvent::LineTo(x, y) => {
                    self.path.line_to(self.map(x as f32, y as f32));
                }
                OutlineEvent::QuadTo(cx, cy, x, y) => {
                    self.path.quadratic_bezier_to(
                        self.map(cx as f32, cy as f32),
                        self.map(x as f32, y as f32),
                    );
                }
                OutlineEvent::CubicTo(cx0, cy0, cx1, cy1, x, y) => {
                    self.path.cubic_bezier_to(
                        self.map(cx0 as f32, cy0 as f32),
                        self.map(cx1 as f32, cy1 as f32),
                        self.map(x as f32, y as f32),
                    );
                }
            }
        }
        if open {
            self.path.close();
        }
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
@group(0) @binding(7) var<storage, read> fill_planes: array<vec4<f32>>;

fn convex_area(p: vec2<f32>, poly_id: u32) -> f32 {
    var poly: array<vec2<f32>, 24>;
    poly[0] = vec2<f32>(-0.5, -0.5);
    poly[1] = vec2<f32>(0.5, -0.5);
    poly[2] = vec2<f32>(0.5, 0.5);
    poly[3] = vec2<f32>(-0.5, 0.5);
    var count = 4u;
    var out: array<vec2<f32>, 24>;
    for (var plane_index = 0u; plane_index < 20u; plane_index = plane_index + 1u) {
        let pl = fill_planes[poly_id * 20u + plane_index];
        let pn = pl.xy;
        let d = pl.z - dot(pn, p);
        var out_count = 0u;
        var prev = poly[count - 1u];
        var prev_in = dot(pn, prev) <= d;
        for (var i = 0u; i < count; i = i + 1u) {
            let cur = poly[i];
            let cur_in = dot(pn, cur) <= d;
            if (cur_in != prev_in) {
                let denom = select(dot(pn, cur - prev), 1.0, abs(dot(pn, cur - prev)) < 1e-9);
                let cut = clamp((d - dot(pn, prev)) / denom, 0.0, 1.0);
                out[out_count] = prev + (cur - prev) * cut;
                out_count = out_count + 1u;
            }
            if (cur_in) {
                out[out_count] = cur;
                out_count = out_count + 1u;
            }
            prev = cur;
            prev_in = cur_in;
        }
        count = out_count;
        if count == 0u {
            return 0.0;
        }
        for (var i = 0u; i < count; i = i + 1u) {
            poly[i] = out[i];
        }
    }
    if count < 3u {
        return 0.0;
    }
    var area = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let j = (i + 1u) % count;
        area = area + poly[i].x * poly[j].y - poly[j].x * poly[i].y;
    }
    return clamp(abs(area) * 0.5, 0.0, 1.0);
}

struct SolidOut {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec4<f32>,
    @location(1) @interpolate(flat) seg: vec4<f32>,
    @location(2) @interpolate(flat) clip: vec2<f32>,
};

@vertex
fn vs_solid(
    @location(0) position: vec2<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) seg: vec4<f32>,
    @location(3) clip: vec2<f32>,
) -> SolidOut {
    var out: SolidOut;
    out.position = vec4<f32>(position, 0.0, 1.0);
    out.colour = colour;
    out.seg = seg;
    out.clip = clip;
    return out;
}

// Fixed-point hairline coverage matching tiny-skia's analytic FreeType
// rasteriser: endpoints are 26.6 fixed point device pixels, chosen by the
// major axis, and each major pixel column/row gets a linear split across two
// minor pixels scaled by the fraction of the first/last pixel the segment
// actually covers.  Running the same arithmetic per fragment keeps GPU
// hairlines identical to the CPU reference even across thousands of stacked
// translucent strokes.
fn floor_div64(v: i32) -> i32 {
    if v >= 0 {
        return v / 64;
    }
    return -(((-v) + 63) / 64);
}

fn ceil_div64(v: i32) -> i32 {
    return floor_div64(v + 63);
}

fn contribution64(v: i32) -> i32 {
    return ((v - 1) & 63) + 1;
}

fn hairline_alpha(px: i32, py: i32, seg: vec4<f32>, clip: vec2<f32>) -> i32 {
    var x0 = i32(seg.x);
    var y0 = i32(seg.y);
    var x1 = i32(seg.z);
    var y1 = i32(seg.w);
    let dx = abs(x1 - x0);
    let dy = abs(y1 - y0);
    if dx == 0 && dy == 0 {
        return 0;
    }
    let sub_left = max(floor_div64(min(x0, x1)) - 1, 0);
    let sub_right = min(ceil_div64(max(x0, x1)) + 1, i32(clip.x));
    let sub_top = max(floor_div64(min(y0, y1)) - 1, 0);
    let sub_bottom = min(ceil_div64(max(y0, y1)) + 1, i32(clip.y));
    if sub_left >= sub_right || sub_top >= sub_bottom {
        return 0;
    }
    if px < sub_left || px >= sub_right || py < sub_top || py >= sub_bottom {
        return 0;
    }
    if dx > dy {
        if x0 > x1 {
            let tx = x0;
            x0 = x1;
            x1 = tx;
            let ty = y0;
            y0 = y1;
            y1 = ty;
        }
        var istart = floor_div64(x0);
        var istop = ceil_div64(x1);
        var scale_start = 64;
        var scale_stop = 0;
        if istop - istart == 1 {
            scale_start = x1 - x0;
        } else {
            scale_start = 64 - (x0 & 63);
            scale_stop = x1 & 63;
        }
        var slope = 0;
        var fstart = y0 << 10;
        if y0 != y1 {
            slope = ((y1 - y0) << 16) / (x1 - x0);
            fstart = fstart + floor_div64(slope * (32 - (x0 & 63)) + 32);
        }
        if istart >= sub_right || istop <= sub_left {
            return 0;
        }
        if istart < sub_left {
            fstart = fstart + slope * (sub_left - istart);
            istart = sub_left;
            scale_start = 64;
            if istop - istart == 1 {
                scale_start = contribution64(x1);
                scale_stop = 0;
            }
        }
        if istop > sub_right {
            istop = sub_right;
            scale_stop = 0;
        }
        if px < istart || px >= istop {
            return 0;
        }
        var m = 64;
        if px == istart {
            m = scale_start;
        } else if scale_stop > 0 && px == istop - 1 {
            m = scale_stop;
        }
        if m <= 0 {
            return 0;
        }
        // The CPU cap clamps the first shifted minor coordinate at zero and
        // every line step re-clamps, so a line entering from outside the page
        // is pulled onto the first row instead of extrapolating from its
        // off-page centre.
        let fy = max(max(fstart + 32768, 0) + (px - istart) * slope, 0);
        let v = fy;
        let lower = v >> 16;
        let a = (v >> 8) & 255;
        var minor = 0;
        if y0 == y1 {
            if py == lower {
                minor = a;
            } else if lower >= 1 && py == lower - 1 {
                minor = 255 - a;
            }
        } else {
            let base = max(lower, 1);
            if py == base {
                minor = a;
            } else if py == base - 1 {
                minor = 255 - a;
            }
        }
        return (minor * m) >> 6;
    }
    if y0 > y1 {
        let tx = x0;
        x0 = x1;
        x1 = tx;
        let ty = y0;
        y0 = y1;
        y1 = ty;
    }
    var istart = floor_div64(y0);
    var istop = ceil_div64(y1);
    var scale_start = 64;
    var scale_stop = 0;
    if istop - istart == 1 {
        scale_start = y1 - y0;
    } else {
        scale_start = 64 - (y0 & 63);
        scale_stop = y1 & 63;
    }
    var slope = 0;
    var fstart = x0 << 10;
    if x0 != x1 {
        slope = ((x1 - x0) << 16) / (y1 - y0);
        fstart = fstart + floor_div64(slope * (32 - (y0 & 63)) + 32);
    }
    if istart >= sub_bottom || istop <= sub_top {
        return 0;
    }
    if istart < sub_top {
        fstart = fstart + slope * (sub_top - istart);
        istart = sub_top;
        scale_start = 64;
        if istop - istart == 1 {
            scale_start = contribution64(y1);
            scale_stop = 0;
        }
    }
    if istop > sub_bottom {
        istop = sub_bottom;
        scale_stop = 0;
    }
    if py < istart || py >= istop {
        return 0;
    }
    var m = 64;
    if py == istart {
        m = scale_start;
    } else if scale_stop > 0 && py == istop - 1 {
        m = scale_stop;
    }
    if m <= 0 {
        return 0;
    }
    let fx = max(max(fstart + 32768, 0) + (py - istart) * slope, 0);
    let v = fx;
    let right = v >> 16;
    let a = (v >> 8) & 255;
    var minor = 0;
    if x0 == x1 && right == 0 && px == 0 {
        minor = 255 - ((255 - a) * a) / 255;
    } else {
        let base = max(right, 1);
        if px == base {
            minor = a;
        } else if px == base - 1 {
            minor = 255 - a;
        }
    }
    return (minor * m) >> 6;
}

@fragment
fn fs_solid(in: SolidOut) -> @location(0) vec4<f32> {
    let a = in.seg.xy;
    let b = in.seg.zw;
    if all(a == b) {
        if in.clip.x < 0.0 {
            let poly_id = u32(-in.clip.x - 1.0);
            let pc = floor(in.position.xy) + vec2<f32>(0.5, 0.5);
            return in.colour * convex_area(pc, poly_id);
        }
        return in.colour;
    }
    let p = vec2<i32>(floor(in.position.xy));
    let alpha = hairline_alpha(p.x, p.y, in.seg, in.clip);
    return in.colour * (f32(alpha) / 255.0);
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

@group(0) @binding(0) var content_texture: texture_2d<f32>;
@group(0) @binding(1) var content_sampler: sampler;
@group(1) @binding(0) var mask_texture: texture_2d<f32>;
@group(1) @binding(1) var mask_sampler: sampler;

@fragment
fn fs_masked(in: TextureOut) -> @location(0) vec4<f32> {
    let content = textureSample(content_texture, content_sampler, in.uv);
    let mask = textureSample(mask_texture, mask_sampler, in.uv);
    var value = mask.a;
    if (in.tint.a < 0.0) {
        // pdfium: FXRGB2GRAY(r, g, b) = (b*11 + g*59 + r*30) / 100, integer.
        let rgb = mask.rgb * 255.0;
        let r = u32(round(rgb.r));
        let g = u32(round(rgb.g));
        let b = u32(round(rgb.b));
        value = f32((b * 11u + g * 59u + r * 30u) / 100u) / 255.0;
    }
    return content * value;
}

struct BlendParams {
    mode: u32,
    alpha: f32,
    pad: vec2<f32>,
};

@group(0) @binding(0) var backdrop_texture: texture_2d<f32>;
@group(0) @binding(1) var backdrop_sampler: sampler;
@group(1) @binding(0) var source_texture: texture_2d<f32>;
@group(1) @binding(1) var source_sampler: sampler;
@group(2) @binding(0) var<uniform> params: BlendParams;

fn lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.3, 0.59, 0.11));
}

fn clip_color(c: vec3<f32>) -> vec3<f32> {
    let l = lum(c);
    let n = min(min(c.r, c.g), c.b);
    let x = max(max(c.r, c.g), c.b);
    var out = c;
    if (n < 0.0) {
        out = l + (c - l) * l / max(l - n, 1e-6);
    }
    if (x > 1.0) {
        out = l + (c - l) * (1.0 - l) / max(x - l, 1e-6);
    }
    return out;
}

fn set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    return clip_color(c + (l - lum(c)));
}

fn sat(c: vec3<f32>) -> f32 {
    return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
}

fn set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    let mn = min(min(c.r, c.g), c.b);
    let mx = max(max(c.r, c.g), c.b);
    if (mx <= mn) {
        return out;
    }
    let mid = c.r + c.g + c.b - mn - mx;
    var sorted_min = mn;
    var sorted_mid = mid;
    var sorted_max = mx;
    out.g = (sorted_mid - sorted_min) * s / max(sorted_max - sorted_min, 1e-6);
    out.b = s;
    out.r = 0.0;
    if (c.r == mn) { return vec3<f32>(out.r, out.b, out.g); }
    if (c.g == mn) { return vec3<f32>(out.g, out.r, out.b); }
    return vec3<f32>(out.b, out.g, out.r);
}

fn blend_channel(mode: u32, cb: f32, cs: f32) -> f32 {
    switch mode {
        case 1u: { return cb * cs; }
        case 2u: { return cb + cs - cb * cs; }
        case 3u: {
            if (cb <= 0.5) { return cb * 2.0 * cs; }
            return cb + (2.0 * cs - 1.0) - cb * (2.0 * cs - 1.0);
        }
        case 4u: { return min(cb, cs); }
        case 5u: { return max(cb, cs); }
        case 6u: {
            if (cb <= 0.0) { return 0.0; }
            if (cs >= 1.0) { return 1.0; }
            return min(1.0, cb / max(1.0 - cs, 1e-6));
        }
        case 7u: {
            if (cb >= 1.0) { return 1.0; }
            if (cs <= 0.0) { return 0.0; }
            return 1.0 - min(1.0, (1.0 - cb) / max(cs, 1e-6));
        }
        case 8u: {
            if (cs <= 0.5) { return cb * 2.0 * cs; }
            return cb + (2.0 * cs - 1.0) - cb * (2.0 * cs - 1.0);
        }
        case 9u: {
            if (cs <= 0.5) {
                return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
            }
            let d = sqrt(cb);
            return cb + (2.0 * cs - 1.0) * (d - cb);
        }
        case 10u: { return abs(cb - cs); }
        case 11u: { return cb + cs - 2.0 * cb * cs; }
        default: { return cs; }
    }
}

fn blend(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    if (mode <= 11u) {
        return vec3<f32>(
            blend_channel(mode, cb.r, cs.r),
            blend_channel(mode, cb.g, cs.g),
            blend_channel(mode, cb.b, cs.b),
        );
    }
    switch mode {
        case 12u: { return set_lum(set_sat(cs, sat(cb)), lum(cb)); }
        case 13u: { return set_lum(set_sat(cb, sat(cs)), lum(cb)); }
        case 14u: { return set_lum(cs, lum(cb)); }
        case 15u: { return set_lum(cb, lum(cs)); }
        default: { return cs; }
    }
}

@fragment
fn fs_blend(in: TextureOut) -> @location(0) vec4<f32> {
    var back = textureSample(backdrop_texture, backdrop_sampler, in.uv);
    var src = textureSample(source_texture, source_sampler, in.uv) * in.tint.a;
    let ab = back.a;
    let as_ = src.a;
    let cb = back.rgb / max(ab, 1e-6);
    let cs = src.rgb / max(as_, 1e-6);
    let b = blend(params.mode, cb, cs);
    let rgb = (1.0 - as_) * back.rgb + (1.0 - ab) * src.rgb + as_ * ab * b;
    return vec4<f32>(rgb, as_ + ab * (1.0 - as_));
}
"#;
