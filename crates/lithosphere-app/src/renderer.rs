//! `wgpu` rendering pipeline for the 3D/2D planet mesh, integrated into `eframe`
//! via `eframe::egui_wgpu::CallbackTrait`.
//!
//! Note: We always import `eframe::wgpu` directly (never a standalone `wgpu` crate)
//! so our GPU types always match the exact version re-exported by `eframe`.

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use lithosphere_core::{PhysicalPlanet, SeamSplitMesh};

/// Per-vertex data uploaded to the GPU for the antimeridian-split, pole-safe icosphere mesh.
///
/// `#[repr(C)]` guarantees predictable C-style field order in memory, while
/// `bytemuck::Pod` + `Zeroable` lets us safely cast `&[PlanetVertex]` to `&[u8]`
/// for zero-copy GPU buffer uploads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PlanetVertex {
    /// Unit-sphere 3D position `(x, y, z)` (identical across duplicated seam vertices so
    /// 3D Globe rendering stays 100% seamless and watertight).
    pub position: [f32; 3],
    /// Pre-unwrapped spherical `(lat_rad, lon_rad)` strictly inside `[-PI/2, PI/2] x [-PI, PI]`
    /// with zero antimeridian wrap discontinuity inside any triangle.
    pub lat_lon: [f32; 2],
    /// Surface elevation in meters (used starting in Phase 3; `0.0` in Phases 1–2).
    pub elevation: f32,
}

impl PlanetVertex {
    /// Describes how `wgpu` unpacks each `PlanetVertex` into `@location(0..=2)`
    /// of `vs_main` inside `shaders/planet.wgsl`.
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3, // position
            1 => Float32x2, // lat_lon (unwrapped radians)
            2 => Float32,   // elevation
        ],
    };

    /// Builds an antimeridian-split, pole-safe GPU vertex & index buffer from `PhysicalPlanet`.
    pub fn build_mesh(planet: &PhysicalPlanet) -> (Vec<Self>, Vec<u32>) {
        let split = SeamSplitMesh::from_planet(planet);
        let vertices = split
            .vertices
            .into_iter()
            .map(|v| Self {
                position: v.position.to_array(),
                lat_lon: [v.lat_rad, v.lon_rad],
                elevation: v.elevation,
            })
            .collect();

        (vertices, split.indices)
    }
}

/// Frame-level shader uniforms matching `struct PlanetUniforms` in `shaders/planet.wgsl`.
///
/// Every field is 16-byte aligned (`mat4x4` or `vec4`) to satisfy WGSL uniform layout rules.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PlanetUniforms {
    /// Combined `projection * view` matrix (column-major, right-handed, `[0, 1]` depth).
    pub view_proj: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, zoom]`.
    pub camera_pos_zoom: [f32; 4],
    /// `[hit_x, hit_y, hit_z, active]` where `active = 1.0` when cursor hits the globe/map.
    pub hover_pos_active: [f32; 4],
    /// `[dark_mode, show_layout_guides, show_graticule, morph_t]`.
    pub flags: [f32; 4],
    /// `[center_dir.x, center_dir.y, center_dir.z, merc_scale]` for tangent-plane `Auto` morph.
    pub morph_center_dir_scale: [f32; 4],
    /// `[east.x, east.y, east.z, merc_center_x]`.
    pub morph_east_merc_x: [f32; 4],
    /// `[north.x, north.y, north.z, merc_center_y]`.
    pub morph_north_merc_y: [f32; 4],
    /// `[flat_center_x, flat_center_y, flat_half_width, flat_half_height]` for locked `Flat` mode.
    pub flat_camera: [f32; 4],
    /// `[locked_flat_mode, flat_projection_id, hover_flat_x, hover_flat_y]`.
    pub proj_params: [f32; 4],
}

impl Default for PlanetUniforms {
    fn default() -> Self {
        Self {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos_zoom: [0.0, 0.0, 3.0, 1.0],
            hover_pos_active: [0.0, 0.0, 0.0, 0.0],
            flags: [0.0, 0.0, 1.0, 0.0],
            morph_center_dir_scale: [0.0, 0.0, 1.0, 1.0],
            morph_east_merc_x: [1.0, 0.0, 0.0, 0.0],
            morph_north_merc_y: [0.0, 1.0, 0.0, 0.0],
            flat_camera: [0.0, 0.0, std::f32::consts::PI, std::f32::consts::FRAC_PI_2],
            proj_params: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Persistent GPU objects stored inside `egui_wgpu`'s `CallbackResources` map.
pub struct PlanetGpuResources {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl PlanetGpuResources {
    /// Compiles `shaders/planet.wgsl`, allocates GPU vertex/index/uniform buffers,
    /// and registers the resources with `eframe`'s `wgpu` renderer.
    pub fn initialize(render_state: &RenderState, planet: &PhysicalPlanet) {
        let device = &render_state.device;
        let target_format = render_state.target_format;

        // 1. Load & compile the WGSL shader module at startup.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lithosphere_planet_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/planet.wgsl").into()),
        });

        // 2. Pack the antimeridian-split, pole-safe Level-6 icosphere into GPU buffers.
        let (vertices, indices) = PlanetVertex::build_mesh(planet);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet_vertex_buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet_index_buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });

        // 3. Create the per-frame uniform buffer (updated every frame via `queue.write_buffer`).
        let initial_uniforms = PlanetUniforms::default();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet_uniform_buffer"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // 4. Bind Group Layout & Bind Group: exposes `uniform_buffer` at `@group(0) @binding(0)`.
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet_uniform_bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planet_uniform_bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        // 5. Pipeline Layout & Render Pipeline.
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planet_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // Both the 3D unit sphere AND all 4 flat 2D projections preserve outward CCW triangle
        // winding, so `cull_mode: Some(Face::Back)` draws only the front hemisphere in 3D and
        // every map polygon cleanly in 2D without needing a separate depth attachment.
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planet_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(PlanetVertex::LAYOUT)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let resources = Self {
            pipeline,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            uniform_buffer,
            bind_group,
        };

        render_state
            .renderer
            .write()
            .callback_resources
            .insert(resources);
    }
}

/// Per-frame `egui_wgpu` paint callback submitted inside the central viewport panel.
pub struct PlanetPaintCallback {
    pub uniforms: PlanetUniforms,
}

impl PlanetPaintCallback {
    /// Wraps this callback into an `egui::PaintCallback` scoped to `viewport_rect`.
    pub fn into_paint_callback(self, viewport_rect: egui::Rect) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(viewport_rect, self)
    }
}

impl CallbackTrait for PlanetPaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get::<PlanetGpuResources>() {
            // Upload this frame's camera, morph state, projection ID, hover reticle, and theme flags.
            queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<PlanetGpuResources>() {
            render_pass.set_pipeline(&res.pipeline);
            render_pass.set_bind_group(0, &res.bind_group, &[]);
            render_pass.set_vertex_buffer(0, res.vertex_buffer.slice(..));
            render_pass.set_index_buffer(res.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..res.index_count, 0, 0..1);
        }
    }
}
