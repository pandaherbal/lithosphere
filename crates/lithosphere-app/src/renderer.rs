//! `wgpu` rendering pipelines for the 3D/2D planet mesh and screen-space vector rivers,
//! integrated into `eframe` via `eframe::egui_wgpu::CallbackTrait`.
//!
//! Note: We always import `eframe::wgpu` directly (never a standalone `wgpu` crate)
//! so our GPU types always match the exact version re-exported by `eframe`.

use crate::wind::WindTrailVertex;
use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use lithosphere_core::{
    SeamSplitMesh, SphereTriSampler, World, river_segment_crosses_seam, vec3_to_lat_lon,
    wrap_longitude,
};
use std::sync::Arc;

/// Per-vertex data uploaded to the GPU for the antimeridian-split, pole-safe icosphere mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PlanetVertex {
    /// Unit-sphere 3D position `(x, y, z)`.
    pub position: [f32; 3],
    /// Pre-unwrapped spherical `(lat_rad, lon_rad)` strictly inside `[-PI/2, PI/2] x [-PI, PI]`.
    pub lat_lon: [f32; 2],
    /// Surface elevation in meters (`-11000.0 .. +9000.0`).
    pub elevation: f32,
    /// Smooth local East/North elevation gradients (meters per radian) for hillshade.
    pub slope_en: [f32; 2],
    /// Tectonic visualization metadata: `[plate_hue, plate_boundary_flag]`.
    pub plate_meta: [f32; 2],
    /// Climate data: `[rainfall_mm, temperature_c, biome_id, current_anomaly_c]`.
    pub climate_meta: [f32; 4],
    /// Hydrology & override data: `[is_lake, is_locked, wind_zonal, wind_meridional]`.
    pub hydro_meta: [f32; 4],
    /// Geomorphology & watershed metadata: `[saline_or_playa, wetland_or_reef, basin_hue, is_divide]`.
    pub geo_meta: [f32; 4],
}

impl PlanetVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3, // position
            1 => Float32x2, // lat_lon
            2 => Float32,   // elevation
            3 => Float32x2, // slope_en
            4 => Float32x2, // plate_meta
            5 => Float32x4, // climate_meta
            6 => Float32x4, // hydro_meta
            7 => Float32x4, // geo_meta
        ],
    };

    /// Builds an antimeridian-split, pole-safe GPU vertex & index buffer from `World`
    /// centered on `central_meridian_rad`.
    pub fn build_mesh(world: &World, central_meridian_rad: f32) -> (Vec<Self>, Vec<u32>) {
        let split = SeamSplitMesh::from_world_with_meridian(world, central_meridian_rad);
        let vertices = split
            .vertices
            .into_iter()
            .map(|v| Self {
                position: v.position.to_array(),
                lat_lon: [v.lat_rad, v.lon_rad],
                elevation: v.elevation,
                slope_en: [v.slope_e, v.slope_n],
                plate_meta: [v.plate_color, v.plate_boundary],
                climate_meta: [
                    v.rainfall_mm,
                    v.temperature_c,
                    v.biome_id,
                    v.current_anomaly_c,
                ],
                hydro_meta: [v.lake_depth_m, v.is_locked, v.wind_zonal, v.wind_meridional],
                geo_meta: v.geo_meta,
            })
            .collect();

        (vertices, split.indices)
    }
}

/// Per-vertex payload for screen-space rounded-capsule vector river polylines (`shaders/lines.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LineVertex {
    pub pos_a: [f32; 3],
    pub pos_b: [f32; 3],
    pub lat_lon_a: [f32; 2],
    pub lat_lon_b: [f32; 2],
    /// `[end_select (0/1), side (-1/+1), radius_a_px, radius_b_px]`.
    pub params: [f32; 4],
    /// `[flux_a, flux_b, stream_order, branch_max_flux]`.
    pub flow_meta: [f32; 4],
    /// `[raw_elev_a, raw_elev_b, base_lake_sdf_a, base_lake_sdf_b]` for exact GPU shoreline & live sea-level clipping.
    pub elev_lake_ab: [f32; 4],
    /// `[slope_e_a, slope_n_a, slope_e_b, slope_n_b]` for exact fractal coast/fjord parity with `planet.wgsl`.
    pub slope_ab: [f32; 4],
    /// `[rain_a, temp_a, rain_b, temp_b]` for exact glacial shield lake clipping parity with `planet.wgsl`.
    pub climate_ab: [f32; 4],
}

impl LineVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3, // pos_a
            1 => Float32x3, // pos_b
            2 => Float32x2, // lat_lon_a
            3 => Float32x2, // lat_lon_b
            4 => Float32x4, // params
            5 => Float32x4, // flow_meta
            6 => Float32x4, // elev_lake_ab
            7 => Float32x4, // slope_ab
            8 => Float32x4, // climate_ab
        ],
    };

    /// Packs extracted vector river polylines into screen-space tapered-capsule quads,
    /// cleanly omitting segments crossing the flat-map seam so flat projections never stretch.
    pub fn build_river_mesh(world: &World, central_meridian_rad: f32) -> (Vec<Self>, Vec<u32>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        if world.hydrology.rivers.is_empty() {
            return (vertices, indices);
        }

        let sampler = SphereTriSampler::new(world);
        let mut hint = 0u32;

        // Refined cartographic hairline hierarchy: crisp ~0.18 px base radius on tributaries
        // scaling gently by `sqrt(flux)` up to ~0.95 px on giant continental trunks so rivers
        // stay delicate at globe distance and naturally proportional when zoomed in.
        let radius_from_flux = |f: f32| -> f32 {
            (0.14 + (f.max(0.0) / 85_000.0).sqrt() * 0.56).clamp(0.18, 0.95)
        };

        for river in &world.hydrology.rivers {
            if river.points.len() < 2 {
                continue;
            }
            let order = river.stream_order as f32;
            let branch_max = river.max_flux;
            for seg in river.points.windows(2) {
                let a = seg[0];
                let b = seg[1];
                if river_segment_crosses_seam(a, b, central_meridian_rad) {
                    continue;
                }

                // Subdivide long river chords (~> 14 km) so per-segment barycentric elevation,
                // slope, lake SDF, rainfall, and temperature never bridge across bays or fjords!
                let seg_dist = a.pos.distance(b.pos);
                let sub_steps = ((seg_dist / 0.0022).ceil() as usize).clamp(1, 8);
                for step in 0..sub_steps {
                    let t0 = step as f32 / sub_steps as f32;
                    let t1 = (step + 1) as f32 / sub_steps as f32;
                    let p0 = a.pos.lerp(b.pos, t0).normalize_or(a.pos);
                    let p1 = a.pos.lerp(b.pos, t1).normalize_or(b.pos);
                    let (lat0, lon0) = vec3_to_lat_lon(p0);
                    let (lat1, lon1) = vec3_to_lat_lon(p1);
                    let f0 = a.flux + (b.flux - a.flux) * t0;
                    let f1 = a.flux + (b.flux - a.flux) * t1;

                    let (elev_a, slope_a, lake_a, rain_a, temp_a) =
                        sampler.sample_river_vertex_meta(p0, &mut hint);
                    let (elev_b, slope_b, lake_b, rain_b, temp_b) =
                        sampler.sample_river_vertex_meta(p1, &mut hint);
                    let elev_lake_ab = [elev_a, elev_b, lake_a, lake_b];
                    let slope_ab = [slope_a[0], slope_a[1], slope_b[0], slope_b[1]];
                    let climate_ab = [rain_a, temp_a, rain_b, temp_b];

                    let radius_a = radius_from_flux(f0);
                    let radius_b = radius_from_flux(f1);

                    let base = vertices.len() as u32;
                    let pa = p0.to_array();
                    let pb = p1.to_array();
                    let lla = [lat0, wrap_longitude(lon0 - central_meridian_rad)];
                    let llb = [lat1, wrap_longitude(lon1 - central_meridian_rad)];
                    let flow_meta = [f0, f1, order, branch_max];

                    vertices.push(Self {
                        pos_a: pa,
                        pos_b: pb,
                        lat_lon_a: lla,
                        lat_lon_b: llb,
                        params: [0.0, -1.0, radius_a, radius_b],
                        flow_meta,
                        elev_lake_ab,
                        slope_ab,
                        climate_ab,
                    });
                    vertices.push(Self {
                        pos_a: pa,
                        pos_b: pb,
                        lat_lon_a: lla,
                        lat_lon_b: llb,
                        params: [0.0, 1.0, radius_a, radius_b],
                        flow_meta,
                        elev_lake_ab,
                        slope_ab,
                        climate_ab,
                    });
                    vertices.push(Self {
                        pos_a: pa,
                        pos_b: pb,
                        lat_lon_a: lla,
                        lat_lon_b: llb,
                        params: [1.0, 1.0, radius_a, radius_b],
                        flow_meta,
                        elev_lake_ab,
                        slope_ab,
                        climate_ab,
                    });
                    vertices.push(Self {
                        pos_a: pa,
                        pos_b: pb,
                        lat_lon_a: lla,
                        lat_lon_b: llb,
                        params: [1.0, -1.0, radius_a, radius_b],
                        flow_meta,
                        elev_lake_ab,
                        slope_ab,
                        climate_ab,
                    });

                    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                }
            }
        }

        (vertices, indices)
    }
}

/// Complete ready-to-upload planet + vector rivers mesh built off the UI thread.
pub struct GpuWorldMeshes {
    pub planet_vertices: Vec<PlanetVertex>,
    pub planet_indices: Vec<u32>,
    pub river_vertices: Vec<LineVertex>,
    pub river_indices: Vec<u32>,
}

impl GpuWorldMeshes {
    pub fn build(world: &World, central_meridian_rad: f32) -> Self {
        let (planet_vertices, planet_indices) =
            PlanetVertex::build_mesh(world, central_meridian_rad);
        let (river_vertices, river_indices) =
            LineVertex::build_river_mesh(world, central_meridian_rad);
        Self {
            planet_vertices,
            planet_indices,
            river_vertices,
            river_indices,
        }
    }
}

pub type GpuMeshPayload = Arc<GpuWorldMeshes>;
pub type GpuWindPayload = Arc<(Vec<WindTrailVertex>, Vec<u32>)>;

/// Frame-level shader uniforms shared by `planet.wgsl` and `lines.wgsl` (240 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PlanetUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos_zoom: [f32; 4],
    pub hover_pos_active: [f32; 4],
    /// `[dark_mode, show_layout_guides, show_graticule, morph_t]`.
    pub flags: [f32; 4],
    pub morph_center_dir_scale: [f32; 4],
    pub morph_east_merc_x: [f32; 4],
    pub morph_north_merc_y: [f32; 4],
    pub flat_camera: [f32; 4],
    /// `[locked_flat_mode, flat_projection_id, hover_flat_x, hover_flat_y]`.
    pub proj_params: [f32; 4],
    /// `[visual_mode_id, sea_level_offset_m, show_plate_bounds, target_is_srgb]`.
    pub visual_params: [f32; 4],
    /// `[brush_radius_rad, scientific_overlay_id, viewport_w_px, viewport_h_px]`.
    pub brush_viewport: [f32; 4],
    /// `[seed_ox, seed_oy, seed_oz, mesh_level]` for deterministic per-world glacial micro-detail.
    pub seed_params: [f32; 4],
    /// `[central_meridian_rad, 0.0, 0.0, 0.0]` for flat-map longitude framing.
    pub frame_params: [f32; 4],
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
            visual_params: [2.0, 0.0, 0.0, 0.0],
            brush_viewport: [0.0, 0.0, 1280.0, 720.0],
            seed_params: [1.7, 3.1, 5.3, 7.0],
            frame_params: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Persistent GPU pipelines and buffers stored inside `egui_wgpu`'s `CallbackResources`.
pub struct PlanetGpuResources {
    planet_pipeline: wgpu::RenderPipeline,
    river_pipeline: wgpu::RenderPipeline,
    wind_pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_capacity: usize,
    index_count: u32,
    river_vertex_buffer: wgpu::Buffer,
    river_vertex_capacity: usize,
    river_index_buffer: wgpu::Buffer,
    river_index_capacity: usize,
    river_index_count: u32,
    wind_vertex_buffer: wgpu::Buffer,
    wind_vertex_capacity: usize,
    wind_index_buffer: wgpu::Buffer,
    wind_index_capacity: usize,
    wind_index_count: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl PlanetGpuResources {
    /// Compiles `planet.wgsl` + `lines.wgsl`, allocates GPU buffers, and registers them
    /// with `eframe`'s `wgpu` renderer.
    pub fn initialize(render_state: &RenderState, world: &World) {
        let device = &render_state.device;
        let target_format = render_state.target_format;

        let planet_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lithosphere_planet_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/planet.wgsl").into()),
        });
        let lines_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lithosphere_lines_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lines.wgsl").into()),
        });
        let wind_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lithosphere_wind_lines_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/wind_lines.wgsl").into()),
        });

        let meshes = GpuWorldMeshes::build(world, 0.0);
        let vertex_capacity = meshes.planet_vertices.len().max(1);
        let index_capacity = meshes.planet_indices.len().max(1);

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet_vertex_buffer"),
            contents: bytemuck::cast_slice(&meshes.planet_vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet_index_buffer"),
            contents: bytemuck::cast_slice(&meshes.planet_indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });

        // Allocate non-empty river buffers (wgpu requires non-zero buffer sizes for binding).
        let (river_vertex_buffer, river_vertex_capacity) = if meshes.river_vertices.is_empty() {
            let dummy = [LineVertex::zeroed(); 4];
            (
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("river_vertex_buffer"),
                    contents: bytemuck::cast_slice(&dummy),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
                dummy.len(),
            )
        } else {
            (
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("river_vertex_buffer"),
                    contents: bytemuck::cast_slice(&meshes.river_vertices),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
                meshes.river_vertices.len(),
            )
        };

        let (river_index_buffer, river_index_capacity) = if meshes.river_indices.is_empty() {
            let dummy = [0u32; 6];
            (
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("river_index_buffer"),
                    contents: bytemuck::cast_slice(&dummy),
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                }),
                dummy.len(),
            )
        } else {
            (
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("river_index_buffer"),
                    contents: bytemuck::cast_slice(&meshes.river_indices),
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                }),
                meshes.river_indices.len(),
            )
        };

        let dummy_wind_v = [WindTrailVertex::zeroed(); 4];
        let dummy_wind_i = [0u32; 6];
        let wind_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_vertex_buffer"),
            contents: bytemuck::cast_slice(&dummy_wind_v),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let wind_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_index_buffer"),
            contents: bytemuck::cast_slice(&dummy_wind_i),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });

        let initial_uniforms = PlanetUniforms::default();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet_uniform_buffer"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planet_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // 1. Main Planet Surface Pipeline (Depth32Float write enabled).
        let planet_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planet_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &planet_shader,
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
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &planet_shader,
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

        // 2. Screen-Space Vector River Pipeline (depth test against planet, read-only depth, alpha blended).
        let river_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("river_lines_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &lines_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(LineVertex::LAYOUT)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // Screen-space expanded quads can face either winding cleanly
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &lines_shader,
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

        // 3. Animated Wind Streamline Pipeline (`wind_lines.wgsl`, alpha-blended glowing ribbons).
        let wind_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wind_lines_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &wind_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(WindTrailVertex::LAYOUT)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &wind_shader,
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
            planet_pipeline,
            river_pipeline,
            wind_pipeline,
            vertex_buffer,
            vertex_capacity,
            index_buffer,
            index_capacity,
            index_count: meshes.planet_indices.len() as u32,
            river_vertex_buffer,
            river_vertex_capacity,
            river_index_buffer,
            river_index_capacity,
            river_index_count: meshes.river_indices.len() as u32,
            wind_vertex_buffer,
            wind_vertex_capacity: dummy_wind_v.len(),
            wind_index_buffer,
            wind_index_capacity: dummy_wind_i.len(),
            wind_index_count: 0,
            uniform_buffer,
            bind_group,
        };

        render_state
            .renderer
            .write()
            .callback_resources
            .insert(resources);
    }

    fn upload_meshes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, meshes: &GpuWorldMeshes) {
        if meshes.planet_vertices.len() <= self.vertex_capacity {
            queue.write_buffer(
                &self.vertex_buffer,
                0,
                bytemuck::cast_slice(&meshes.planet_vertices),
            );
        } else {
            self.vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("planet_vertex_buffer"),
                contents: bytemuck::cast_slice(&meshes.planet_vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            self.vertex_capacity = meshes.planet_vertices.len();
        }

        if meshes.planet_indices.len() <= self.index_capacity {
            queue.write_buffer(
                &self.index_buffer,
                0,
                bytemuck::cast_slice(&meshes.planet_indices),
            );
        } else {
            self.index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("planet_index_buffer"),
                contents: bytemuck::cast_slice(&meshes.planet_indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });
            self.index_capacity = meshes.planet_indices.len();
        }
        self.index_count = meshes.planet_indices.len() as u32;

        // Upload vector river buffers.
        if !meshes.river_vertices.is_empty() && !meshes.river_indices.is_empty() {
            if meshes.river_vertices.len() <= self.river_vertex_capacity {
                queue.write_buffer(
                    &self.river_vertex_buffer,
                    0,
                    bytemuck::cast_slice(&meshes.river_vertices),
                );
            } else {
                self.river_vertex_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("river_vertex_buffer"),
                        contents: bytemuck::cast_slice(&meshes.river_vertices),
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    });
                self.river_vertex_capacity = meshes.river_vertices.len();
            }

            if meshes.river_indices.len() <= self.river_index_capacity {
                queue.write_buffer(
                    &self.river_index_buffer,
                    0,
                    bytemuck::cast_slice(&meshes.river_indices),
                );
            } else {
                self.river_index_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("river_index_buffer"),
                        contents: bytemuck::cast_slice(&meshes.river_indices),
                        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    });
                self.river_index_capacity = meshes.river_indices.len();
            }
            self.river_index_count = meshes.river_indices.len() as u32;
        } else {
            self.river_index_count = 0;
        }
    }

    fn upload_wind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[WindTrailVertex],
        inds: &[u32],
    ) {
        if verts.is_empty() || inds.is_empty() {
            self.wind_index_count = 0;
            return;
        }
        if verts.len() <= self.wind_vertex_capacity {
            queue.write_buffer(&self.wind_vertex_buffer, 0, bytemuck::cast_slice(verts));
        } else {
            self.wind_vertex_buffer =
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("wind_vertex_buffer"),
                    contents: bytemuck::cast_slice(verts),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                });
            self.wind_vertex_capacity = verts.len();
        }
        if inds.len() <= self.wind_index_capacity {
            queue.write_buffer(&self.wind_index_buffer, 0, bytemuck::cast_slice(inds));
        } else {
            self.wind_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wind_index_buffer"),
                contents: bytemuck::cast_slice(inds),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });
            self.wind_index_capacity = inds.len();
        }
        self.wind_index_count = inds.len() as u32;
    }
}

/// Per-frame `egui_wgpu` paint callback rendering the planet surface, rivers & animated wind trails.
pub struct PlanetPaintCallback {
    pub uniforms: PlanetUniforms,
    pub mesh_update: Option<GpuMeshPayload>,
    pub wind_update: Option<GpuWindPayload>,
    pub show_rivers: bool,
    pub show_winds: bool,
}

impl PlanetPaintCallback {
    pub fn into_paint_callback(self, viewport_rect: egui::Rect) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(viewport_rect, self)
    }
}

impl CallbackTrait for PlanetPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get_mut::<PlanetGpuResources>() {
            if let Some(meshes) = &self.mesh_update {
                res.upload_meshes(device, queue, meshes);
            }
            if let Some(wind_payload) = &self.wind_update {
                res.upload_wind(device, queue, &wind_payload.0, &wind_payload.1);
            }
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
            // 1. Draw the planet mesh (writes depth to Depth32Float).
            render_pass.set_pipeline(&res.planet_pipeline);
            render_pass.set_bind_group(0, &res.bind_group, &[]);
            render_pass.set_vertex_buffer(0, res.vertex_buffer.slice(..));
            render_pass.set_index_buffer(res.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..res.index_count, 0, 0..1);

            // 2. Draw camera-facing vector river polylines on top using the same depth buffer.
            if self.show_rivers && res.river_index_count > 0 {
                render_pass.set_pipeline(&res.river_pipeline);
                render_pass.set_bind_group(0, &res.bind_group, &[]);
                render_pass.set_vertex_buffer(0, res.river_vertex_buffer.slice(..));
                render_pass
                    .set_index_buffer(res.river_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..res.river_index_count, 0, 0..1);
            }

            // 3. Draw animated `earth.nullschool.net`-style wind streamlines when active.
            if self.show_winds && res.wind_index_count > 0 {
                render_pass.set_pipeline(&res.wind_pipeline);
                render_pass.set_bind_group(0, &res.bind_group, &[]);
                render_pass.set_vertex_buffer(0, res.wind_vertex_buffer.slice(..));
                render_pass
                    .set_index_buffer(res.wind_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..res.wind_index_count, 0, 0..1);
            }
        }
    }
}
