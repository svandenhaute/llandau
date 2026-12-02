//! Drawing a timeline at one moment: paths tessellated into triangles (lyon),
//! images as textured quads, all into a supersampled, multisampled target
//! that is then averaged down into the window or an offscreen texture.
//! A fade's shapes are drawn into a transparent layer of the same size, which
//! is then blended over the slide with the fade's opacity: they cover each
//! other as they will at the end, and blend with whatever is already there.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use lyon::math::point;
use lyon::path::Path;
use lyon::tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, LineCap, LineJoin, StrokeOptions,
    StrokeTessellator, StrokeVertex, VertexBuffers,
};
use wgpu::util::DeviceExt;

use super::labels::Labels;
use super::timeline::{Cap, Item, Join, Shape, Style, Timeline, TraceBox};
use super::zoom::Zoom;
use crate::render::GpuBuffer;

const SAMPLES: u32 = 4;
/// Supersampling on top of the multisampling: rendered at this many times the size.
const SUPERSAMPLE: u32 = 2;
/// Tessellation tolerance, in pixels of the supersampled target.
const TOLERANCE: f32 = 0.25;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// An image to draw: RGBA, rows top to bottom.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShapeVertex {
    position: [f32; 2],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageVertex {
    position: [f32; 2],
    uv: [f32; 2],
    opacity: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    /// frame units to clip space, the zoom included
    scale: [f32; 2],
    /// the frame point drawn at the middle (the zoom's center)
    offset: [f32; 2],
    srgb: f32,
    _pad: [f32; 3],
}

#[derive(Default)]
struct Mesh {
    vertices: Vec<ShapeVertex>,
    indices: Vec<u32>,
}

enum Command {
    Shapes(std::ops::Range<u32>),
    Image { image: usize, first: u32 },
    Live { viewer: usize, first: u32 },
    Trace(usize),
    /// shapes drawn into the layer, then the layer blended over the slide as quad `first`
    Layer { shapes: std::ops::Range<u32>, first: u32 },
}

/// Where a trace's boxes go: its rectangle (left, top, width, height in frame units),
/// the time window shown in it (µs), its rows, and the narrowest box (frame units: a pixel).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TraceUniform {
    rect: [f32; 4],
    window: [f32; 2],
    rows: f32,
    min_width: f32,
}

/// A trace's boxes on the GPU (uploaded once) and its uniform.
struct TraceGpu {
    boxes: wgpu::Buffer,
    count: u32,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
}

struct Targets {
    size: (u32, u32),
    msaa: wgpu::TextureView,
    resolved: wgpu::TextureView,
    blit_group: wgpu::BindGroup,
    /// the fade layer (made when a fade is first drawn)
    layer: Option<LayerTargets>,
}

struct LayerTargets {
    msaa: wgpu::TextureView,
    resolved: wgpu::TextureView,
    group: wgpu::BindGroup,
}

pub struct Painter {
    shape_pipeline: wgpu::RenderPipeline,
    image_pipeline: wgpu::RenderPipeline,
    layer_pipeline: wgpu::RenderPipeline,
    blit_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    blit_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    frame_buffer: wgpu::Buffer,
    frame_group: wgpu::BindGroup,
    blit_frame_buffer: wgpu::Buffer,
    blit_frame_group: wgpu::BindGroup,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    images: Vec<wgpu::BindGroup>,
    /// live views' pictures, by viewer
    live: HashMap<usize, wgpu::BindGroup>,
    /// where live views are drawn instead of their span's rectangle (one opening up), by viewer
    pub live_rects: HashMap<usize, [f32; 4]>,
    /// the live view drawn over the other ones (the open one)
    pub live_top: Option<usize>,
    trace_pipeline: wgpu::RenderPipeline,
    trace_uniform_layout: wgpu::BindGroupLayout,
    traces: Vec<TraceGpu>,
    /// the time window (µs) each trace shows: the whole trace until the player zooms it
    pub trace_windows: Vec<[f32; 2]>,
    /// the traces' labels, and the cursor (pixels) whose box gets a tooltip
    pub labels: Labels,
    pub hover: Option<(f64, f64)>,
    /// the clicked box (trace, box index): its launch arrows are drawn
    pub selected: Option<(usize, usize)>,
    targets: Option<Targets>,
    /// tessellations of unchanged shapes, by shape id, at `cache_tolerance`
    cache: HashMap<usize, Mesh>,
    cache_tolerance: f32,
    /// this frame's geometry (rewritten each frame)
    vertices: GpuBuffer,
    indices: GpuBuffer,
    quads: GpuBuffer,
}

impl Painter {
    pub fn new(device: &wgpu::Device) -> Painter {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/slides.wgsl"));
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("image"),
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
        let uniform = |label| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<FrameUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &uniform_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
            });
            (buffer, group)
        };
        let (frame_buffer, frame_group) = uniform("frame");
        let (blit_frame_buffer, blit_frame_group) = uniform("blit frame");
        let shape_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shapes"),
            bind_group_layouts: &[Some(&uniform_layout)],
            immediate_size: 0,
        });
        let textured_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("images"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let attribute = |shader_location, offset, format| wgpu::VertexAttribute { format, offset, shader_location };
        let shape_attributes =
            [attribute(0, 0, wgpu::VertexFormat::Float32x2), attribute(1, 8, wgpu::VertexFormat::Float32x4)];
        let image_attributes = [
            attribute(0, 0, wgpu::VertexFormat::Float32x2),
            attribute(1, 8, wgpu::VertexFormat::Float32x2),
            attribute(2, 16, wgpu::VertexFormat::Float32),
        ];
        // binding 2: group 1's other bindings are the images' in the same shader module
        let trace_uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trace"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("traces"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&trace_uniform_layout)],
            immediate_size: 0,
        });
        let trace_attributes = [
            attribute(0, 0, wgpu::VertexFormat::Float32),
            attribute(1, 4, wgpu::VertexFormat::Float32),
            attribute(2, 8, wgpu::VertexFormat::Float32),
            attribute(3, 12, wgpu::VertexFormat::Float32x4),
        ];
        let pipeline = |label, layout: &wgpu::PipelineLayout, entry: &str, fragment: &str, stride: usize, attributes: &[wgpu::VertexAttribute], step_mode| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(&format!("{entry}_vs")),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: stride as u64,
                        step_mode,
                        attributes,
                    })],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState { count: SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(&format!("{fragment}_fs")),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let per_vertex = wgpu::VertexStepMode::Vertex;
        let shape_pipeline =
            pipeline("shapes", &shape_layout, "shape", "shape", std::mem::size_of::<ShapeVertex>(), &shape_attributes, per_vertex);
        let image_pipeline =
            pipeline("images", &textured_layout, "image", "image", std::mem::size_of::<ImageVertex>(), &image_attributes, per_vertex);
        let layer_pipeline =
            pipeline("layers", &textured_layout, "image", "layer", std::mem::size_of::<ImageVertex>(), &image_attributes, per_vertex);
        // one quad per box: its six vertices made in the shader
        let trace_pipeline = pipeline(
            "traces",
            &trace_layout,
            "trace",
            "shape",
            std::mem::size_of::<TraceBox>(),
            &trace_attributes,
            wgpu::VertexStepMode::Instance,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Painter {
            shape_pipeline,
            image_pipeline,
            layer_pipeline,
            blit_pipelines: HashMap::new(),
            blit_layout: textured_layout,
            shader,
            frame_buffer,
            frame_group,
            blit_frame_buffer,
            blit_frame_group,
            texture_layout,
            sampler,
            images: Vec::new(),
            live: HashMap::new(),
            live_rects: HashMap::new(),
            live_top: None,
            trace_pipeline,
            trace_uniform_layout,
            traces: Vec::new(),
            trace_windows: Vec::new(),
            labels: Labels::default(),
            hover: None,
            selected: None,
            targets: None,
            cache: HashMap::new(),
            cache_tolerance: 0.0,
            vertices: GpuBuffer::new(wgpu::BufferUsages::VERTEX),
            indices: GpuBuffer::new(wgpu::BufferUsages::INDEX),
            quads: GpuBuffer::new(wgpu::BufferUsages::VERTEX),
        }
    }

    fn upload_images(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, images: &[Image]) {
        for image in &images[self.images.len()..] {
            let levels = mip_levels(image);
            let texture = device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("image"),
                    size: wgpu::Extent3d { width: image.width, height: image.height, depth_or_array_layers: 1 },
                    mip_level_count: levels.len() as u32,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &levels.concat(),
            );
            let view = texture.create_view(&Default::default());
            self.images.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("image"),
                layout: &self.texture_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            }));
        }
    }

    /// The picture of a live view (drawn by its viewer), sampled as written.
    pub fn set_live(&mut self, device: &wgpu::Device, viewer: usize, view: &wgpu::TextureView) {
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("live"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.live.insert(viewer, group);
    }

    /// The timeline's traces not uploaded yet, each shown whole.
    pub fn upload_traces(&mut self, device: &wgpu::Device, timeline: &Timeline) {
        for trace in &timeline.traces[self.traces.len()..] {
            let boxes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("trace boxes"),
                contents: bytemuck::cast_slice(&trace.boxes),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trace"),
                size: std::mem::size_of::<TraceUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("trace"),
                layout: &self.trace_uniform_layout,
                entries: &[wgpu::BindGroupEntry { binding: 2, resource: uniform.as_entire_binding() }],
            });
            self.traces.push(TraceGpu { boxes, count: trace.boxes.len() as u32, uniform, group });
            self.trace_windows.push([0.0, trace.duration]);
        }
    }

    /// A multisampled target and its resolved copy (readable as a texture), with a bind group for it.
    fn make_targets(&self, device: &wgpu::Device, size: (u32, u32), label: &str) -> (wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup) {
        let texture = |label: &str, samples, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let msaa = texture(&format!("{label} msaa"), SAMPLES, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let resolved = texture(
            &format!("{label} resolved"),
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolved) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        (msaa, resolved, group)
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, size: (u32, u32), layer: bool) {
        if !matches!(&self.targets, Some(t) if t.size == size) {
            let (msaa, resolved, blit_group) = self.make_targets(device, size, "slides");
            self.targets = Some(Targets { size, msaa, resolved, blit_group, layer: None });
        }
        if layer && self.targets.as_ref().unwrap().layer.is_none() {
            let (msaa, resolved, group) = self.make_targets(device, size, "layer");
            self.targets.as_mut().unwrap().layer = Some(LayerTargets { msaa, resolved, group });
        }
    }

    fn blit_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        self.blit_pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("blit"),
                layout: Some(&self.blit_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("blit_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("blit_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Draw `timeline` at `time` into `target` (`size` pixels, in `format`),
    /// letterboxed to the frame's aspect ratio, magnified by `zoom`. `images` are the timeline's.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        timeline: &Timeline,
        images: &[Image],
        time: f64,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        zoom: &Zoom,
    ) {
        self.upload_images(device, queue, images);
        self.upload_traces(device, timeline);
        let viewport = letterbox(timeline.frame, size);
        let max = device.limits().max_texture_dimension_2d;
        let inner = (
            ((viewport[2] as u32) * SUPERSAMPLE).clamp(1, max),
            ((viewport[3] as u32) * SUPERSAMPLE).clamp(1, max),
        );
        self.ensure_targets(device, inner, false);

        // tessellate, in drawing order; a fade's shapes (same layer and opacity) form a run
        let tolerance = TOLERANCE * timeline.frame[0] / inner.0 as f32;
        if (tolerance - self.cache_tolerance).abs() > 0.25 * self.cache_tolerance {
            self.cache.clear();
            self.cache_tolerance = tolerance;
        }
        let tolerance = self.cache_tolerance;
        let mut mesh = Mesh::default();
        let mut image_vertices: Vec<ImageVertex> = Vec::new();
        let mut commands: Vec<Command> = Vec::new();
        let mut used = std::collections::HashSet::new();
        // the open layer run: (layer, opacity, first index)
        let mut open: Option<(usize, f32, u32)> = None;
        let mut top: Option<Command> = None; // the open live view: drawn last
        // a layer's picture covers the viewport: in frame units, the part of the frame shown
        let whole = [zoom.center[0], zoom.center[1], timeline.frame[0] / zoom.scale, timeline.frame[1] / zoom.scale];
        let close = |open: &mut Option<(usize, f32, u32)>, end: u32, quads: &mut Vec<ImageVertex>, commands: &mut Vec<Command>| {
            if let Some((_, opacity, start)) = open.take() {
                let first = quad(quads, whole, opacity);
                commands.push(Command::Layer { shapes: start..end, first });
            }
        };
        for item in timeline.at(time) {
            let here = mesh.indices.len() as u32;
            let layer = match &item {
                Item::Shape { layer, .. } => *layer,
                _ => None,
            };
            if !matches!((open, layer), (Some((o, p, _)), Some((l, q))) if o == l && p == q) {
                close(&mut open, here, &mut image_vertices, &mut commands);
            }
            match item {
                Item::Shape { shape, id, layer } => {
                    match id {
                        Some(id) => {
                            used.insert(id);
                            let cached = self.cache.entry(id).or_insert_with(|| tessellate(&shape, tolerance));
                            append(&mut mesh, cached);
                        }
                        None => append(&mut mesh, &tessellate(&shape, tolerance)),
                    }
                    let end = mesh.indices.len() as u32;
                    match layer {
                        Some((l, opacity)) => {
                            if open.is_none() {
                                open = Some((l, opacity, here));
                            }
                        }
                        None => match commands.last_mut() {
                            Some(Command::Shapes(range)) if range.end == here => range.end = end,
                            _ => commands.push(Command::Shapes(here..end)),
                        },
                    }
                }
                Item::Image(placement) => {
                    if placement.image >= self.images.len() {
                        continue;
                    }
                    let first = quad(&mut image_vertices, placement.rect, placement.opacity);
                    commands.push(Command::Image { image: placement.image, first });
                }
                Item::Trace { trace, rect } => {
                    let [cx, cy, w, h] = rect;
                    let uniform = TraceUniform {
                        rect: [cx - w / 2.0, cy + h / 2.0, w, h],
                        window: self.trace_windows[trace],
                        rows: timeline.traces[trace].rows.max(1.0),
                        min_width: timeline.frame[0] / (zoom.scale * viewport[2]),
                    };
                    queue.write_buffer(&self.traces[trace].uniform, 0, bytemuck::bytes_of(&uniform));
                    commands.push(Command::Trace(trace));
                }
                Item::Live { viewer, rect, round } => {
                    if self.live.contains_key(&viewer) {
                        let rect = self.live_rects.get(&viewer).copied().unwrap_or(rect);
                        // a negative opacity tells the shader to keep only the inscribed ellipse
                        let first = quad(&mut image_vertices, rect, if round { -1.0 } else { 1.0 });
                        if self.live_top == Some(viewer) {
                            top = Some(Command::Live { viewer, first });
                        } else {
                            commands.push(Command::Live { viewer, first });
                        }
                    }
                }
            }
        }
        close(&mut open, mesh.indices.len() as u32, &mut image_vertices, &mut commands);
        commands.extend(top);
        self.cache.retain(|id, _| used.contains(id));
        if commands.iter().any(|c| matches!(c, Command::Layer { .. })) {
            self.ensure_targets(device, inner, true);
        }

        let frame = FrameUniform {
            scale: [2.0 / timeline.frame[0] * zoom.scale, 2.0 / timeline.frame[1] * zoom.scale],
            offset: zoom.center,
            srgb: 0.0,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));
        let srgb = if format.is_srgb() { 1.0 } else { 0.0 };
        queue.write_buffer(&self.blit_frame_buffer, 0, bytemuck::bytes_of(&FrameUniform { srgb, ..frame }));
        self.vertices.upload(device, queue, &mesh.vertices);
        self.indices.upload(device, queue, &mesh.indices);
        self.quads.upload(device, queue, &image_vertices);

        let blit = self.blit_pipeline(device, format).clone();
        let targets = self.targets.as_ref().unwrap();
        let [r, g, b, a] = timeline.background.map(f64::from);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("slides") });
        let begin = |encoder: &mut wgpu::CommandEncoder, label, msaa, resolved, load| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa,
                    depth_slice: None,
                    resolve_target: Some(resolved),
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.forget_lifetime()
        };
        let shapes = |pass: &mut wgpu::RenderPass<'_>, range: &std::ops::Range<u32>| {
            let (Some(vertices), Some(indices)) = (self.vertices.slice(), self.indices.slice()) else { return };
            pass.set_pipeline(&self.shape_pipeline);
            pass.set_vertex_buffer(0, vertices);
            pass.set_index_buffer(indices, wgpu::IndexFormat::Uint32);
            pass.draw_indexed(range.clone(), 0, 0..1);
        };
        let picture = |pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline, group: &wgpu::BindGroup, first: u32| {
            let Some(quads) = self.quads.slice() else { return };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, group, &[]);
            pass.set_vertex_buffer(0, quads);
            pass.draw(first..first + 6, 0..1);
        };
        {
            let slide = |encoder: &mut wgpu::CommandEncoder, load| begin(encoder, "slide", &targets.msaa, &targets.resolved, load);
            let mut pass = slide(&mut encoder, wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }));
            for command in &commands {
                match command {
                    Command::Shapes(range) => shapes(&mut pass, range),
                    Command::Image { image, first } => picture(&mut pass, &self.image_pipeline, &self.images[*image], *first),
                    Command::Live { viewer, first } => picture(&mut pass, &self.image_pipeline, &self.live[viewer], *first),
                    Command::Trace(trace) => {
                        let gpu = &self.traces[*trace];
                        pass.set_pipeline(&self.trace_pipeline);
                        pass.set_bind_group(1, &gpu.group, &[]);
                        pass.set_vertex_buffer(0, gpu.boxes.slice(..));
                        pass.draw(0..6, 0..gpu.count);
                    }
                    Command::Layer { shapes: range, first } => {
                        // the layer's shapes over transparent black, then the layer over the slide
                        drop(pass);
                        let layer = targets.layer.as_ref().unwrap();
                        let mut layer_pass =
                            begin(&mut encoder, "layer", &layer.msaa, &layer.resolved, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
                        shapes(&mut layer_pass, range);
                        drop(layer_pass);
                        pass = slide(&mut encoder, wgpu::LoadOp::Load);
                        picture(&mut pass, &self.layer_pipeline, &layer.group, *first);
                    }
                }
            }
            drop(pass);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(viewport[0], viewport[1], viewport[2], viewport[3], 0.0, 1.0);
            pass.set_pipeline(&blit);
            pass.set_bind_group(0, &self.blit_frame_group, &[]);
            pass.set_bind_group(1, &targets.blit_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        self.labels.draw(device, queue, timeline, &self.trace_windows, time, target, format, size, zoom, self.hover, self.selected);
    }
}

/// The largest rectangle of the frame's aspect ratio centered in `size`, whole pixels.
pub fn letterbox(frame: [f32; 2], size: (u32, u32)) -> [f32; 4] {
    let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
    let scale = (w / frame[0]).min(h / frame[1]);
    let (vw, vh) = ((frame[0] * scale).round().max(1.0), (frame[1] * scale).round().max(1.0));
    [((w - vw) / 2.0).floor(), ((h - vh) / 2.0).floor(), vw, vh]
}

/// A textured rectangle (center, width, height); returns its first vertex.
fn quad(vertices: &mut Vec<ImageVertex>, rect: [f32; 4], opacity: f32) -> u32 {
    let [cx, cy, w, h] = rect;
    let (x0, x1, y0, y1) = (cx - w / 2.0, cx + w / 2.0, cy - h / 2.0, cy + h / 2.0);
    let first = vertices.len() as u32;
    let v = |x, y, u, v| ImageVertex { position: [x, y], uv: [u, v], opacity };
    vertices.extend([
        v(x0, y1, 0.0, 0.0),
        v(x0, y0, 0.0, 1.0),
        v(x1, y1, 1.0, 0.0),
        v(x1, y1, 1.0, 0.0),
        v(x0, y0, 0.0, 1.0),
        v(x1, y0, 1.0, 1.0),
    ]);
    first
}

fn append(mesh: &mut Mesh, part: &Mesh) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.extend_from_slice(&part.vertices);
    mesh.indices.extend(part.indices.iter().map(|i| i + base));
}

fn build_path(points: &[[f32; 2]]) -> (Path, bool) {
    let mut builder = Path::builder();
    let mut open = false;
    let mut start = [0.0f32; 2];
    let mut last = [f32::NAN; 2];
    let mut any = false;
    for c in points.chunks_exact(4) {
        if c[0] != last {
            if open {
                builder.end(last == start);
            }
            builder.begin(point(c[0][0], c[0][1]));
            open = true;
            start = c[0];
        }
        builder.cubic_bezier_to(point(c[1][0], c[1][1]), point(c[2][0], c[2][1]), point(c[3][0], c[3][1]));
        last = c[3];
        any = true;
    }
    if open {
        builder.end(last == start);
    }
    (builder.build(), any)
}

fn tessellate(shape: &Shape, tolerance: f32) -> Mesh {
    if !shape.style.stacked {
        return tessellate_path(&shape.points, &shape.style, tolerance);
    }
    // each subpath over the ones before it: its fill covers their strokes
    let mut mesh = Mesh::default();
    let mut start = 0;
    for k in (4..shape.points.len()).step_by(4) {
        if shape.points[k] != shape.points[k - 1] {
            append(&mut mesh, &tessellate_path(&shape.points[start..k], &shape.style, tolerance));
            start = k;
        }
    }
    append(&mut mesh, &tessellate_path(&shape.points[start..], &shape.style, tolerance));
    mesh
}

fn tessellate_path(points: &[[f32; 2]], style: &Style, tolerance: f32) -> Mesh {
    let mut buffers: VertexBuffers<ShapeVertex, u32> = VertexBuffers::new();
    let (path, any) = build_path(points);
    if !any {
        return Mesh::default();
    }
    if style.fill[3] > 0.0 {
        let color = style.fill;
        let _ = FillTessellator::new().tessellate_path(
            &path,
            &FillOptions::tolerance(tolerance).with_fill_rule(FillRule::NonZero),
            &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| ShapeVertex { position: v.position().to_array(), color }),
        );
    }
    if style.stroke[3] > 0.0 && style.width > 0.0 {
        let color = style.stroke;
        let join = match style.join {
            Join::Miter => LineJoin::Miter,
            Join::Round => LineJoin::Round,
            Join::Bevel => LineJoin::Bevel,
        };
        let cap = match style.cap {
            Cap::Butt => LineCap::Butt,
            Cap::Round => LineCap::Round,
            Cap::Square => LineCap::Square,
        };
        let options = StrokeOptions::tolerance(tolerance)
            .with_line_width(style.width)
            .with_line_join(join)
            .with_miter_limit(10.0)
            .with_line_cap(cap);
        let _ = StrokeTessellator::new().tessellate_path(
            &path,
            &options,
            &mut BuffersBuilder::new(&mut buffers, |v: StrokeVertex| ShapeVertex { position: v.position().to_array(), color }),
        );
    }
    Mesh { vertices: buffers.vertices, indices: buffers.indices }
}

/// The image and its halvings down to 1 pixel (2x2 box filter), for minification.
fn mip_levels(image: &Image) -> Vec<Vec<u8>> {
    let mut levels = vec![image.pixels.clone()];
    let (mut w, mut h) = (image.width as usize, image.height as usize);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let previous = levels.last().unwrap();
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                        sum += previous[(sy * w + sx) * 4 + c] as u32;
                    }
                    next[(y * nw + x) * 4 + c] = (sum / 4) as u8;
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_keeps_the_aspect_ratio() {
        assert_eq!(letterbox([16.0, 9.0], (1600, 900)), [0.0, 0.0, 1600.0, 900.0]);
        assert_eq!(letterbox([16.0, 9.0], (1600, 1000)), [0.0, 50.0, 1600.0, 900.0]);
        assert_eq!(letterbox([16.0, 9.0], (2000, 900)), [200.0, 0.0, 1600.0, 900.0]);
    }

    #[test]
    fn mip_levels_halve() {
        let image = Image { width: 4, height: 2, pixels: vec![255; 32] };
        let levels = mip_levels(&image);
        assert_eq!(levels.iter().map(Vec::len).collect::<Vec<_>>(), vec![32, 8, 4]);
    }
}
