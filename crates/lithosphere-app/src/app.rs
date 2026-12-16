//! Top-level desktop application state, background simulation worker bridge,
//! interactive 3D/2D hybrid paint brushes, viewport interaction, and `eframe::App`.

use crate::camera::GlobeCamera;
use crate::labels::{self, LabelVisibility};
use crate::renderer::{
    GpuMeshPayload, GpuWorldMeshes, PlanetGpuResources, PlanetPaintCallback, PlanetUniforms,
};
use crate::tools::{CursorTelemetry, raycast_viewport};
use crate::transect::TransectState;
use crate::ui::{self, ThemePalette};
use crate::wind::{OceanCurrentParticleSystem, WindParticleSystem};
use crossbeam_channel::{Receiver, Sender};
use eframe::egui::{self, Color32, PointerButton, Pos2, Sense, Vec2};
use glam::Vec3;
use lithosphere_core::{
    ClimateConfig, DEFAULT_SUBDIVISION_LEVEL, DirtyStages, ExportVisualStyle, FlatProjection,
    HydrologyConfig, LithoProjectFile, MAX_SUBDIVISION_LEVEL, OutlineExportLayers, PaintBrushTool,
    PoliticalEra, ProjectPreferences, ProjectionExportConfig, TectonicConfig, WilsonStatus, World,
    WorldStartMode, XyzTileExportConfig, export_geojson, export_heightmap_16bit_png_with_meridian,
    export_projection_png, export_vector_svg, export_xyz_tiles, find_optimal_central_meridian,
    load_project_file, save_project_file, wrap_longitude,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Default deterministic seed for initial startup.
const INITIAL_SEED: u64 = 2026_0101;

/// User-selectable playback speed presets for live tectonics animation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackSpeed {
    Quarter,
    Half,
    Normal,
    Double,
}

impl PlaybackSpeed {
    #[allow(dead_code)]
    pub const ALL: [Self; 4] = [Self::Quarter, Self::Half, Self::Normal, Self::Double];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Quarter => "0.25x",
            Self::Half => "0.5x",
            Self::Normal => "1x",
            Self::Double => "2x",
        }
    }

    pub const fn tick_interval_ms(self) -> u128 {
        match self {
            Self::Quarter => 640,
            Self::Half => 360,
            Self::Normal => 180,
            Self::Double => 90,
        }
    }
}

/// Active UI theme (Section 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Paper,
    BlueprintDark,
}

impl ThemeMode {
    pub const fn toggled(self) -> Self {
        match self {
            Self::Paper => Self::BlueprintDark,
            Self::BlueprintDark => Self::Paper,
        }
    }
}

/// The 4 focused studio workspaces in the left panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveStage {
    Planet,
    Sculpt,
    Climate,
    Export,
}

impl ActiveStage {
    #[allow(dead_code)]
    pub const ALL: [Self; 4] = [
        Self::Planet,
        Self::Sculpt,
        Self::Climate,
        Self::Export,
    ];

    pub const fn tab_label(self) -> &'static str {
        match self {
            Self::Planet => "Planet",
            Self::Sculpt => "Sculpt",
            Self::Climate => "Climate",
            Self::Export => "Export",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Planet => "Planet & Tectonics",
            Self::Sculpt => "Sculpt Terrain",
            Self::Climate => "Climate & Rivers",
            Self::Export => "Labels & Export",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::Planet => "Seed, plate drift & mesh detail",
            Self::Sculpt => "Non-destructive elevation brushes",
            Self::Climate => "Rainfall, erosion, sea level & watersheds",
            Self::Export => "Map labels, PNGs, heightmaps & tiles",
        }
    }

    pub const fn shortcut_hint(self) -> &'static str {
        match self {
            Self::Planet => "1",
            Self::Sculpt => "2",
            Self::Climate => "3",
            Self::Export => "4",
        }
    }
}

/// Viewport projection mode switcher (Section 6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Auto,
    Globe,
    Flat,
}

impl ViewMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Globe => "Globe",
            Self::Flat => "Flat",
        }
    }
}

/// Visual rendering mode enum (Section 6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualMode {
    GoogleMaps,
    TopographicAtlas,
    Satellite,
    Scientific,
}

impl VisualMode {
    #[allow(dead_code)]
    pub const ALL: [Self; 4] = [
        Self::GoogleMaps,
        Self::TopographicAtlas,
        Self::Satellite,
        Self::Scientific,
    ];

    pub const TOP_BAR_ORDER: [Self; 4] = [
        Self::Satellite,
        Self::GoogleMaps,
        Self::TopographicAtlas,
        Self::Scientific,
    ];

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::GoogleMaps => "Maps",
            Self::TopographicAtlas => "Atlas",
            Self::Satellite => "Satellite",
            Self::Scientific => "Data",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::GoogleMaps => "Google Maps Style",
            Self::TopographicAtlas => "Topographic Atlas",
            Self::Satellite => "Earth-like Satellite",
            Self::Scientific => "Scientific Overlays",
        }
    }

    pub const fn shader_id(self) -> u32 {
        match self {
            Self::GoogleMaps => 0,
            Self::TopographicAtlas => 1,
            Self::Satellite => 2,
            Self::Scientific => 3,
        }
    }

    pub const fn from_id(id: u8) -> Self {
        match id {
            0 => Self::GoogleMaps,
            1 => Self::TopographicAtlas,
            2 => Self::Satellite,
            _ => Self::Scientific,
        }
    }

    pub const fn to_export_style(self, overlay: ScientificOverlay) -> ExportVisualStyle {
        match self {
            Self::GoogleMaps => ExportVisualStyle::GoogleMaps,
            Self::TopographicAtlas => ExportVisualStyle::TopographicAtlas,
            Self::Satellite => ExportVisualStyle::Satellite,
            Self::Scientific => ExportVisualStyle::Scientific(overlay.shader_id() as u8),
        }
    }
}

/// Sub-modes available when `VisualMode::Scientific` is active (Section 6.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScientificOverlay {
    #[default]
    TectonicPlates,
    ElevationHeatmap,
    Rainfall,
    Temperature,
    KoppenClimate,
    WindsAndCurrents,
    OceanCurrents,
    Watersheds,
}

impl ScientificOverlay {
    pub const ALL: [Self; 8] = [
        Self::TectonicPlates,
        Self::ElevationHeatmap,
        Self::Rainfall,
        Self::Temperature,
        Self::KoppenClimate,
        Self::WindsAndCurrents,
        Self::OceanCurrents,
        Self::Watersheds,
    ];

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::TectonicPlates => "Plates",
            Self::ElevationHeatmap => "Elevation",
            Self::Rainfall => "Rainfall",
            Self::Temperature => "Temp",
            Self::KoppenClimate => "Biomes",
            Self::WindsAndCurrents => "Winds",
            Self::OceanCurrents => "Currents",
            Self::Watersheds => "Basins",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::TectonicPlates => "Tectonic Plates",
            Self::ElevationHeatmap => "Elevation Heatmap",
            Self::Rainfall => "Rainfall (mm/yr)",
            Self::Temperature => "Temperature (C)",
            Self::KoppenClimate => "Koppen-Geiger Climate",
            Self::WindsAndCurrents => "Atmospheric Winds",
            Self::OceanCurrents => "Ocean Currents",
            Self::Watersheds => "Drainage Basins & Divides",
        }
    }

    pub const fn shader_id(self) -> u32 {
        match self {
            Self::TectonicPlates => 0,
            Self::ElevationHeatmap => 1,
            Self::Rainfall => 2,
            Self::Temperature => 3,
            Self::KoppenClimate => 4,
            Self::WindsAndCurrents => 5,
            Self::OceanCurrents => 6,
            Self::Watersheds => 7,
        }
    }

    pub const fn from_id(id: u8) -> Self {
        match id {
            0 => Self::TectonicPlates,
            1 => Self::ElevationHeatmap,
            2 => Self::Rainfall,
            3 => Self::Temperature,
            4 => Self::KoppenClimate,
            5 => Self::WindsAndCurrents,
            6 => Self::OceanCurrents,
            _ => Self::Watersheds,
        }
    }
}

/// Country label display format (Section 5.6 — defaults to `Long (Formal)`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountryLabelMode {
    LongFormal,
    Short,
}

enum WorkerRequest {
    RebuildWorld {
        seed: u64,
        config: TectonicConfig,
        climate: ClimateConfig,
        hydrology: HydrologyConfig,
    },
    StepTectonics {
        dt_myr: f32,
    },
    SimulateMyr {
        total_myr: f32,
        step_dt: f32,
    },
    SetFrozen(bool),
    PaintStamp {
        center: Vec3,
        tool: PaintBrushTool,
        radius_rad: f32,
        strength: f32,
        flatten_target_m: f32,
    },
    ClearTerrainOverrides,
    SmoothSawtooth,
    RebuildSurface {
        climate: ClimateConfig,
        hydrology: HydrologyConfig,
    },
    SubdivideToHighRes,
    SetCentralMeridian {
        central_meridian_rad: f32,
    },
    SaveProject {
        path: PathBuf,
        preferences: ProjectPreferences,
    },
    LoadProject {
        path: PathBuf,
    },
    ExportProjectionPng {
        path: PathBuf,
        config: ProjectionExportConfig,
        sea_level_offset_m: f32,
    },
    ExportVectorSvg {
        path: PathBuf,
        projection: FlatProjection,
        central_meridian_rad: f32,
        include_rivers: bool,
        include_labels: bool,
    },
    ExportGeoJson {
        path: PathBuf,
    },
    ExportHeightmap {
        path: PathBuf,
        width: u32,
        height: u32,
        central_meridian_rad: f32,
    },
    ExportXyzTiles {
        dir: PathBuf,
        config: XyzTileExportConfig,
    },
}

enum WorkerResponse {
    WorldUpdated {
        world: Box<World>,
        mesh: GpuMeshPayload,
    },
    MeshRebuilt {
        mesh: GpuMeshPayload,
        central_meridian_rad: f32,
    },
    ProjectLoaded {
        world: Box<World>,
        preferences: ProjectPreferences,
        mesh: GpuMeshPayload,
    },
    StatusProgress(String),
    TaskCompleted(String),
    TaskFailed(String),
}

/// Main `eframe` application state for Lithosphere.
pub struct LithosphereApp {
    pub world: World,
    pub dirty: DirtyStages,
    pub camera: GlobeCamera,
    pub cursor_telemetry: Option<CursorTelemetry>,

    // UI shell & view projection state
    pub theme: ThemeMode,
    pub active_stage: ActiveStage,
    pub inspector_open: bool,
    pub show_layout_guides: bool,
    pub show_graticule: bool,
    pub show_plate_boundaries: bool,
    pub show_rivers: bool,
    pub show_wind_streams: bool,
    pub show_ocean_currents: bool,
    #[allow(dead_code)]
    pub show_borders: bool,
    pub show_labels: bool,
    pub label_visibility: LabelVisibility,
    pub view_mode: ViewMode,
    pub flat_projection: FlatProjection,
    /// Target flat-map central meridian in radians (`(-PI, PI]`), used for UI & exports.
    pub flat_central_meridian_rad: f32,
    /// Central meridian matching the currently uploaded GPU planet/river mesh.
    gpu_central_meridian_rad: f32,
    pub visual_mode: VisualMode,
    pub scientific_overlay: ScientificOverlay,
    pub country_label_mode: CountryLabelMode,

    // Stage 4: Export configuration & transient status feedback
    pub export_png_width: u32,
    pub export_outline_width: u32,
    pub export_outline_rivers: bool,
    pub export_outline_layers: OutlineExportLayers,
    pub export_heightmap_width: u32,
    pub export_tile_max_zoom: u8,
    pub export_tile_size: u32,
    pub status_toast: Option<(String, bool, Instant)>,

    // Stage 1: Tectonics state
    pub seed_input: String,
    pub tectonics_playing: bool,
    pub playback_speed: PlaybackSpeed,
    pub plate_count_setting: u8,
    pub continental_ratio_setting: f32,
    pub dt_myr_setting: f32,
    pub custom_myr_input: String,
    pub start_mode_setting: WorldStartMode,

    // Stage 2: Hybrid Paint Brushes, Climate & Hydrology state
    pub brush_tool: PaintBrushTool,
    pub brush_radius_deg: f32,
    pub brush_strength: f32,
    flatten_target_m: f32,
    last_paint_stamp: Instant,
    stroke_needs_surface_rebuild: bool,
    pub moisture_setting: f32,
    pub erosion_setting: f32,
    pub sea_level_offset_m: f32,
    pub max_lake_scale_setting: f32,
    pub transect: TransectState,

    // Stage 3: World & Era state
    pub selected_era: PoliticalEra,
    pub max_countries: u16,
    pub bordergore: f32,

    // Non-blocking background simulation worker channels (Section 2 & 8)
    worker_tx: Sender<WorkerRequest>,
    worker_rx: Receiver<WorkerResponse>,
    pub worker_busy: bool,
    pub worker_status_label: String,
    pending_gpu_mesh: Option<GpuMeshPayload>,
    wind_system: WindParticleSystem,
    current_system: OceanCurrentParticleSystem,
    last_play_dispatch: Instant,
    target_is_srgb: bool,
}

impl LithosphereApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let initial_config = TectonicConfig::default();
        let world = World::with_config(INITIAL_SEED, initial_config);

        ui::apply_theme(&cc.egui_ctx, ThemeMode::Paper);

        let target_is_srgb = if let Some(render_state) = &cc.wgpu_render_state {
            PlanetGpuResources::initialize(render_state, &world);
            render_state.target_format.is_srgb()
        } else {
            false
        };

        // Background worker owns the authoritative `World` (including per-plate rigid buffers).
        let (worker_tx, req_rx) = crossbeam_channel::unbounded::<WorkerRequest>();
        let (resp_tx, worker_rx) = crossbeam_channel::unbounded::<WorkerResponse>();
        let repaint_ctx = cc.egui_ctx.clone();
        let mut worker_world = world.clone();
        let mut worker_meridian_rad: f32 = 0.0;

        let make_ui_snapshot = |w: &World| -> Box<World> {
            let mut snap = w.clone();
            for plate in &mut snap.tectonics.plates {
                plate.cells.clear();
                plate.cells.shrink_to_fit();
            }
            Box::new(snap)
        };
        let ui_world = *make_ui_snapshot(&world);
        let wind_system = WindParticleSystem::new(&ui_world);
        let current_system = OceanCurrentParticleSystem::new(&ui_world);

        std::thread::Builder::new()
            .name("lithosphere-sim-worker".to_string())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    match req {
                        WorkerRequest::RebuildWorld {
                            seed,
                            config,
                            climate,
                            hydrology,
                        } => {
                            let tx_prog = resp_tx.clone();
                            let ctx_prog = repaint_ctx.clone();
                            let w = World::with_full_config_progress(
                                seed,
                                DEFAULT_SUBDIVISION_LEVEL,
                                config,
                                climate,
                                hydrology,
                                move |step, total| {
                                    if step == total {
                                        let _ = tx_prog.send(WorkerResponse::StatusProgress(
                                            "Building climate & rivers...".to_string(),
                                        ));
                                        ctx_prog.request_repaint();
                                    } else if step % 2 == 0 {
                                        let myr = (step as f32 / total.max(1) as f32) * 60.0;
                                        let _ = tx_prog.send(WorkerResponse::StatusProgress(
                                            format!("Simulating tectonics ({myr:.0} / 60 Myr)..."),
                                        ));
                                        ctx_prog.request_repaint();
                                    }
                                },
                            );
                            worker_world = w;
                            let mesh =
                                Arc::new(GpuWorldMeshes::build(&worker_world, worker_meridian_rad));
                            let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                world: make_ui_snapshot(&worker_world),
                                mesh,
                            });
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::StepTectonics { dt_myr } => {
                            worker_world.step_tectonics(dt_myr);
                            let mesh =
                                Arc::new(GpuWorldMeshes::build(&worker_world, worker_meridian_rad));
                            let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                world: make_ui_snapshot(&worker_world),
                                mesh,
                            });
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::SimulateMyr { total_myr, step_dt } => {
                            if !worker_world.tectonics.frozen && total_myr > 0.0 {
                                let dt_base = step_dt.clamp(0.5, 5.0);
                                let mut remaining = total_myr;
                                let mut done = 0.0_f32;
                                let mut tick = 0u32;
                                worker_world
                                    .physical
                                    .elevation
                                    .copy_from_slice(&worker_world.tectonic_elevation);
                                while remaining > 1e-3 {
                                    let dt = remaining.min(dt_base);
                                    lithosphere_core::step_tectonics(
                                        &mut worker_world.physical,
                                        &mut worker_world.tectonics,
                                        worker_world.seed,
                                        dt,
                                    );
                                    remaining -= dt;
                                    done += dt;
                                    tick += 1;
                                    if tick % 2 == 0 || remaining <= 1e-3 {
                                        let _ = resp_tx.send(WorkerResponse::StatusProgress(
                                            format!(
                                                "Simulating tectonics ({done:.0} / {total_myr:.0} Myr)..."
                                            ),
                                        ));
                                        repaint_ctx.request_repaint();
                                    }
                                }
                                worker_world
                                    .tectonic_elevation
                                    .copy_from_slice(&worker_world.physical.elevation);
                                let _ = resp_tx.send(WorkerResponse::StatusProgress(
                                    "Updating climate & rivers...".to_string(),
                                ));
                                repaint_ctx.request_repaint();
                                worker_world.rebuild_surface_and_hydrology();
                                let mesh = Arc::new(GpuWorldMeshes::build(
                                    &worker_world,
                                    worker_meridian_rad,
                                ));
                                let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                    world: make_ui_snapshot(&worker_world),
                                    mesh,
                                });
                                let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                    "Simulated +{total_myr:.1} Myr (age {:.1} Myr)",
                                    worker_world.physical.age_myr
                                )));
                                repaint_ctx.request_repaint();
                            }
                        }
                        WorkerRequest::SetFrozen(frozen) => {
                            worker_world.tectonics.frozen = frozen;
                            worker_world.tectonics.status = if frozen {
                                WilsonStatus::Frozen
                            } else {
                                WilsonStatus::NnrActive
                            };
                        }
                        WorkerRequest::PaintStamp {
                            center,
                            tool,
                            radius_rad,
                            strength,
                            flatten_target_m,
                        } => {
                            if worker_world.apply_brush_stamp(
                                center,
                                tool,
                                radius_rad,
                                strength,
                                flatten_target_m,
                            ) {
                                let mesh = Arc::new(GpuWorldMeshes::build(
                                    &worker_world,
                                    worker_meridian_rad,
                                ));
                                let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                    world: make_ui_snapshot(&worker_world),
                                    mesh,
                                });
                                repaint_ctx.request_repaint();
                            }
                        }
                        WorkerRequest::ClearTerrainOverrides => {
                            worker_world.overrides.clear_terrain_edits();
                            worker_world.rebuild_surface_and_hydrology();
                            let mesh =
                                Arc::new(GpuWorldMeshes::build(&worker_world, worker_meridian_rad));
                            let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                world: make_ui_snapshot(&worker_world),
                                mesh,
                            });
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::SmoothSawtooth => {
                            let polished = worker_world.smooth_sawtooth_coastlines();
                            let mesh =
                                Arc::new(GpuWorldMeshes::build(&worker_world, worker_meridian_rad));
                            let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                world: make_ui_snapshot(&worker_world),
                                mesh,
                            });
                            let msg = if polished > 0 {
                                format!("Smoothed {polished} sawtooth cells")
                            } else {
                                "No sawtooth cliffs detected".to_string()
                            };
                            let _ = resp_tx.send(WorkerResponse::TaskCompleted(msg));
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::RebuildSurface { climate, hydrology } => {
                            worker_world.climate_config = climate;
                            worker_world.hydrology_config = hydrology;
                            worker_world.rebuild_surface_and_hydrology();
                            let mesh =
                                Arc::new(GpuWorldMeshes::build(&worker_world, worker_meridian_rad));
                            let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                world: make_ui_snapshot(&worker_world),
                                mesh,
                            });
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::SubdivideToHighRes => {
                            if worker_world.subdivide_to_high_res() {
                                let mesh = Arc::new(GpuWorldMeshes::build(
                                    &worker_world,
                                    worker_meridian_rad,
                                ));
                                let _ = resp_tx.send(WorkerResponse::WorldUpdated {
                                    world: make_ui_snapshot(&worker_world),
                                    mesh,
                                });
                                repaint_ctx.request_repaint();
                            }
                        }
                        WorkerRequest::SetCentralMeridian {
                            central_meridian_rad,
                        } => {
                            worker_meridian_rad = central_meridian_rad;
                            let mesh =
                                Arc::new(GpuWorldMeshes::build(&worker_world, worker_meridian_rad));
                            let _ = resp_tx.send(WorkerResponse::MeshRebuilt {
                                mesh,
                                central_meridian_rad: worker_meridian_rad,
                            });
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::SaveProject { path, preferences } => {
                            let proj = LithoProjectFile {
                                world: worker_world.clone(),
                                preferences,
                            };
                            match save_project_file(&path, &proj) {
                                Ok(()) => {
                                    let name = path
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| "project.litho".to_string());
                                    let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                        "Saved {name}"
                                    )));
                                }
                                Err(e) => {
                                    let _ = resp_tx
                                        .send(WorkerResponse::TaskFailed(format!("Save failed: {e}")));
                                }
                            }
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::LoadProject { path } => match load_project_file(&path) {
                            Ok(loaded) => {
                                worker_world = loaded.world;
                                let mesh = Arc::new(GpuWorldMeshes::build(
                                    &worker_world,
                                    worker_meridian_rad,
                                ));
                                let _ = resp_tx.send(WorkerResponse::ProjectLoaded {
                                    world: make_ui_snapshot(&worker_world),
                                    preferences: loaded.preferences,
                                    mesh,
                                });
                                repaint_ctx.request_repaint();
                            }
                            Err(e) => {
                                let _ = resp_tx
                                    .send(WorkerResponse::TaskFailed(format!("Load failed: {e}")));
                                repaint_ctx.request_repaint();
                            }
                        },
                        WorkerRequest::ExportProjectionPng {
                            path,
                            config,
                            sea_level_offset_m,
                        } => {
                            if (worker_world.hydrology_config.sea_level_offset_m - sea_level_offset_m)
                                .abs()
                                > 0.5
                            {
                                worker_world.climate_config.sea_level_offset_m = sea_level_offset_m;
                                worker_world.hydrology_config.sea_level_offset_m =
                                    sea_level_offset_m;
                                worker_world.rebuild_surface_and_hydrology();
                            }
                            match export_projection_png(&worker_world, &path, &config) {
                                Ok(()) => {
                                    let name = path
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| "map.png".to_string());
                                    let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                        "Exported {name} ({}x{})",
                                        config.width, config.height
                                    )));
                                }
                                Err(e) => {
                                    let _ = resp_tx.send(WorkerResponse::TaskFailed(format!(
                                        "PNG export failed: {e}"
                                    )));
                                }
                            }
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::ExportVectorSvg {
                            path,
                            projection,
                            central_meridian_rad,
                            include_rivers,
                            include_labels,
                        } => {
                            let h = if projection == FlatProjection::WebMercator {
                                2048
                            } else {
                                1024
                            };
                            match export_vector_svg(
                                &worker_world,
                                &path,
                                projection,
                                central_meridian_rad,
                                2048,
                                h,
                                include_rivers,
                                include_labels,
                            ) {
                                Ok(()) => {
                                    let name = path
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| "map.svg".to_string());
                                    let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                        "Exported vector {name}"
                                    )));
                                }
                                Err(e) => {
                                    let _ = resp_tx.send(WorkerResponse::TaskFailed(format!(
                                        "SVG export failed: {e}"
                                    )));
                                }
                            }
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::ExportGeoJson { path } => {
                            match export_geojson(&worker_world, &path) {
                                Ok(()) => {
                                    let name = path
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| "map.geojson".to_string());
                                    let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                        "Exported GIS {name}"
                                    )));
                                }
                                Err(e) => {
                                    let _ = resp_tx.send(WorkerResponse::TaskFailed(format!(
                                        "GeoJSON export failed: {e}"
                                    )));
                                }
                            }
                            repaint_ctx.request_repaint();
                        }
                        WorkerRequest::ExportHeightmap {
                            path,
                            width,
                            height,
                            central_meridian_rad,
                        } => match export_heightmap_16bit_png_with_meridian(
                            &worker_world,
                            &path,
                            width,
                            height,
                            central_meridian_rad,
                        ) {
                            Ok(()) => {
                                let name = path
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| "heightmap.png".to_string());
                                let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                    "Exported 16-bit {name} ({width}x{height})"
                                )));
                                repaint_ctx.request_repaint();
                            }
                            Err(e) => {
                                let _ = resp_tx.send(WorkerResponse::TaskFailed(format!(
                                    "Heightmap failed: {e}"
                                )));
                                repaint_ctx.request_repaint();
                            }
                        },
                        WorkerRequest::ExportXyzTiles { dir, config } => {
                            let tx_prog = resp_tx.clone();
                            let ctx_prog = repaint_ctx.clone();
                            match export_xyz_tiles(&worker_world, &dir, &config, move |done, total| {
                                if done == total || done % 4 == 0 {
                                    let _ = tx_prog.send(WorkerResponse::StatusProgress(format!(
                                        "Exporting XYZ tiles ({done}/{total})..."
                                    )));
                                    ctx_prog.request_repaint();
                                }
                            }) {
                                Ok(total) => {
                                    let _ = resp_tx.send(WorkerResponse::TaskCompleted(format!(
                                        "Exported {total} XYZ tiles (z0..{})",
                                        config.max_zoom
                                    )));
                                }
                                Err(e) => {
                                    let _ = resp_tx.send(WorkerResponse::TaskFailed(format!(
                                        "Tile export failed: {e}"
                                    )));
                                }
                            }
                            repaint_ctx.request_repaint();
                        }
                    }
                }
            })
            .expect("Failed to spawn lithosphere simulation worker thread");

        Self {
            seed_input: ui_world.seed.to_string(),
            world: ui_world,
            dirty: DirtyStages::all_clean(),
            camera: GlobeCamera::default(),
            cursor_telemetry: None,
            theme: ThemeMode::Paper,
            active_stage: ActiveStage::Planet,
            inspector_open: true,
            show_layout_guides: false,
            show_graticule: true,
            show_plate_boundaries: false,
            show_rivers: true,
            show_wind_streams: false,
            show_ocean_currents: false,
            show_borders: true,
            show_labels: true,
            label_visibility: LabelVisibility::default(),
            view_mode: ViewMode::Auto,
            flat_projection: FlatProjection::WebMercator,
            flat_central_meridian_rad: 0.0,
            gpu_central_meridian_rad: 0.0,
            visual_mode: VisualMode::Satellite,
            scientific_overlay: ScientificOverlay::TectonicPlates,
            country_label_mode: CountryLabelMode::LongFormal,
            export_png_width: 2048,
            export_outline_width: 4096,
            export_outline_rivers: false,
            export_outline_layers: OutlineExportLayers::default(),
            export_heightmap_width: 2048,
            export_tile_max_zoom: 3,
            export_tile_size: 256,
            status_toast: None,
            tectonics_playing: false,
            playback_speed: PlaybackSpeed::Half,
            plate_count_setting: initial_config.plate_count,
            continental_ratio_setting: initial_config.continental_ratio,
            dt_myr_setting: initial_config.dt_myr,
            custom_myr_input: "50".to_string(),
            start_mode_setting: initial_config.start_mode,
            brush_tool: PaintBrushTool::Navigate,
            brush_radius_deg: 5.5,
            brush_strength: 0.55,
            flatten_target_m: 300.0,
            last_paint_stamp: Instant::now(),
            stroke_needs_surface_rebuild: false,
            moisture_setting: 1.0,
            erosion_setting: 0.45,
            sea_level_offset_m: 0.0,
            max_lake_scale_setting: 1.0,
            transect: TransectState::default(),
            selected_era: PoliticalEra::Uninhabited,
            max_countries: PoliticalEra::Uninhabited.default_max_countries(),
            bordergore: 0.2,
            worker_tx,
            worker_rx,
            worker_busy: false,
            worker_status_label: "Simulating...".to_string(),
            pending_gpu_mesh: None,
            wind_system,
            current_system,
            last_play_dispatch: Instant::now(),
            target_is_srgb,
        }
    }

    pub fn current_tectonic_config(&self) -> TectonicConfig {
        TectonicConfig {
            plate_count: self.plate_count_setting,
            continental_ratio: self.continental_ratio_setting,
            dt_myr: self.dt_myr_setting,
            start_mode: self.start_mode_setting,
        }
    }

    pub fn current_climate_config(&self) -> ClimateConfig {
        ClimateConfig {
            moisture_multiplier: self.moisture_setting,
            sea_level_offset_m: self.sea_level_offset_m,
        }
    }

    pub fn current_hydrology_config(&self) -> HydrologyConfig {
        HydrologyConfig {
            erosion_strength: self.erosion_setting,
            sea_level_offset_m: self.sea_level_offset_m,
            max_lake_scale: self.max_lake_scale_setting,
            ..Default::default()
        }
    }

    pub fn set_view_mode(&mut self, next_mode: ViewMode) {
        if self.view_mode == next_mode {
            return;
        }
        let prev = self.view_mode;
        self.view_mode = next_mode;

        if next_mode == ViewMode::Flat && prev != ViewMode::Flat {
            self.camera
                .sync_for_flat_mode(self.flat_projection, self.gpu_central_meridian_rad);
        } else if prev == ViewMode::Flat && next_mode != ViewMode::Flat {
            self.camera
                .sync_for_globe_mode(self.flat_projection, self.gpu_central_meridian_rad);
        }
    }

    pub fn set_flat_projection(&mut self, proj: FlatProjection) {
        if self.flat_projection == proj {
            return;
        }
        let prev_geo = self.flat_projection.inverse(self.camera.flat_center);
        self.flat_projection = proj;
        if let Some((lat, lon)) = prev_geo {
            let new_xy = proj.forward(lat, lon);
            self.camera.target_flat_center = new_xy;
            self.camera.flat_center = new_xy;
        }
        self.camera.clamp_flat_for_projection(proj);
    }

    /// Sets the flat-map central meridian (in radians) and rebuilds the seam-split mesh off-thread.
    pub fn set_flat_central_meridian(&mut self, meridian_rad: f32, recenter_camera: bool) {
        let mut wrapped = wrap_longitude(meridian_rad);
        if wrapped.abs() < 1e-4 {
            wrapped = 0.0;
        }
        let changed = (self.flat_central_meridian_rad - wrapped).abs() > 1e-5;
        self.flat_central_meridian_rad = wrapped;
        if recenter_camera {
            self.camera.cancel_inertia();
            self.camera.flat_center = glam::Vec2::ZERO;
            self.camera.target_flat_center = glam::Vec2::ZERO;
        }
        if changed || (self.gpu_central_meridian_rad - wrapped).abs() > 1e-5 {
            let _ = self.worker_tx.send(WorkerRequest::SetCentralMeridian {
                central_meridian_rad: wrapped,
            });
        }
    }

    /// Finds the optimal central meridian that minimizes land sliced across the flat-map edges
    /// and recenters the flat viewport on it.
    pub fn auto_adjust_flat_frame(&mut self) {
        let best = find_optimal_central_meridian(&self.world.physical, self.sea_level_offset_m);
        self.set_flat_central_meridian(best, true);
        let label = Self::format_central_meridian(self.flat_central_meridian_rad);
        self.status_toast = Some((
            format!("Framed flat map at {label}"),
            false,
            Instant::now(),
        ));
    }

    /// Nudges the flat-map central meridian by `delta_deg` degrees (wrapping cleanly around ±180°).
    pub fn nudge_flat_central_meridian_deg(&mut self, delta_deg: f32) {
        let next = wrap_longitude(self.flat_central_meridian_rad + delta_deg.to_radians());
        self.set_flat_central_meridian(next, false);
    }

    /// Resets the flat-map central meridian back to the 0° Prime Meridian.
    pub fn reset_flat_central_meridian(&mut self) {
        self.set_flat_central_meridian(0.0, true);
    }

    /// Formats a central meridian angle in radians as a concise cartographic label (e.g. `142° E`, `38° W`, `0°`).
    pub fn format_central_meridian(rad: f32) -> String {
        let deg = rad.to_degrees().round() as i32;
        if deg == 0 {
            "0°".to_string()
        } else if deg.abs() == 180 {
            "180°".to_string()
        } else if deg > 0 {
            format!("{deg}° E")
        } else {
            format!("{}° W", -deg)
        }
    }

    pub fn randomize_seed(&mut self) {
        let next = World::next_deterministic_seed(self.world.seed);
        self.seed_input = next.to_string();
        self.tectonics_playing = false;
        self.dispatch_world_rebuild(next);
    }

    pub fn apply_seed_from_input(&mut self) {
        let trimmed = self.seed_input.trim();
        let parsed = trimmed.parse::<u64>().unwrap_or_else(|_| fnv1a_hash(trimmed));
        self.seed_input = parsed.to_string();
        self.tectonics_playing = false;
        self.dispatch_world_rebuild(parsed);
    }

    pub fn regenerate_current_seed(&mut self) {
        self.tectonics_playing = false;
        let seed = self.world.seed;
        self.dispatch_world_rebuild(seed);
    }

    pub fn step_tectonics_once(&mut self, dt_myr: f32) {
        if self.world.tectonics.frozen || self.worker_busy {
            return;
        }
        self.dirty.mark_tectonics_dirty();
        self.worker_busy = true;
        self.worker_status_label = "Stepping tectonics...".to_string();
        self.last_play_dispatch = Instant::now();
        let _ = self.worker_tx.send(WorkerRequest::StepTectonics { dt_myr });
    }

    /// Runs a custom multi-Myr tectonics jump parsed from `custom_myr_input` on the worker thread,
    /// stepping pure tectonics and rebuilding climate/hydrology strictly once at the end.
    pub fn simulate_custom_myr(&mut self) {
        if self.world.tectonics.frozen || self.worker_busy {
            return;
        }
        let cleaned = self
            .custom_myr_input
            .trim()
            .trim_end_matches("Myr")
            .trim_end_matches("myr")
            .trim();
        let Ok(raw_myr) = cleaned.parse::<f32>() else {
            self.status_toast = Some((
                "Enter a valid number of Myr (e.g. 50 or 200)".to_string(),
                true,
                Instant::now(),
            ));
            return;
        };
        if !raw_myr.is_finite() || raw_myr <= 0.0 {
            self.status_toast = Some((
                "Duration must be greater than 0 Myr".to_string(),
                true,
                Instant::now(),
            ));
            return;
        }
        let total_myr = raw_myr.clamp(0.5, 2000.0);
        self.custom_myr_input = if (total_myr - total_myr.round()).abs() < 0.05 {
            format!("{:.0}", total_myr)
        } else {
            format!("{:.1}", total_myr)
        };
        self.tectonics_playing = false;
        self.dirty.mark_tectonics_dirty();
        self.worker_busy = true;
        self.worker_status_label = format!("Simulating tectonics (0 / {total_myr:.0} Myr)...");
        let _ = self.worker_tx.send(WorkerRequest::SimulateMyr {
            total_myr,
            step_dt: self.dt_myr_setting.clamp(1.0, 5.0),
        });
    }

    pub fn set_tectonics_frozen(&mut self, frozen: bool) {
        // High-res subdivided worlds (L8 / L9) stay frozen to keep interactive performance high.
        if self.world.physical.level > DEFAULT_SUBDIVISION_LEVEL && !frozen {
            return;
        }
        self.world.tectonics.frozen = frozen;
        if frozen {
            self.tectonics_playing = false;
            self.world.tectonics.status = WilsonStatus::Frozen;
        } else {
            self.world.tectonics.status = WilsonStatus::NnrActive;
        }
        let _ = self.worker_tx.send(WorkerRequest::SetFrozen(frozen));
    }

    /// Re-runs Climate & Two-Pass Hydrology (lakes, erosion, vector rivers) on the background thread.
    pub fn rebuild_surface_climate_hydrology(&mut self) {
        self.dirty.mark_overrides_dirty();
        self.worker_busy = true;
        self.worker_status_label = "Updating climate & rivers...".to_string();
        let _ = self.worker_tx.send(WorkerRequest::RebuildSurface {
            climate: self.current_climate_config(),
            hydrology: self.current_hydrology_config(),
        });
    }

    /// Clears user terrain paint deltas & cell locks and rebuilds climate/hydrology.
    pub fn clear_terrain_overrides(&mut self) {
        self.dirty.mark_overrides_dirty();
        self.worker_busy = true;
        self.worker_status_label = "Clearing overrides...".to_string();
        let _ = self.worker_tx.send(WorkerRequest::ClearTerrainOverrides);
    }

    /// Runs a surgical volume-preserving Taubin polish on sawtooth coastlines & sheer ridge cliffs.
    pub fn smooth_sawtooth_coastlines(&mut self) {
        if self.worker_busy {
            return;
        }
        self.tectonics_playing = false;
        self.dirty.mark_overrides_dirty();
        self.worker_busy = true;
        self.worker_status_label = "Smoothing sawtooth coastlines...".to_string();
        let _ = self.worker_tx.send(WorkerRequest::SmoothSawtooth);
    }

    /// Subdivides the planet by one level (L7 -> L8 `655k` -> L9 `2.62M` vertices) on the worker thread.
    pub fn subdivide_to_high_res(&mut self) {
        if self.world.physical.level >= MAX_SUBDIVISION_LEVEL || self.worker_busy {
            return;
        }
        let next_level = self.world.physical.level + 1;
        self.tectonics_playing = false;
        self.worker_busy = true;
        self.worker_status_label = if next_level >= MAX_SUBDIVISION_LEVEL {
            format!("Finalizing Level {next_level} (2.6M verts)...")
        } else {
            format!("Subdividing to Level {next_level}...")
        };
        let _ = self.worker_tx.send(WorkerRequest::SubdivideToHighRes);
    }

    /// Resets Tectonics sliders & playback preferences back to factory defaults.
    pub fn reset_tectonic_settings_to_default(&mut self) {
        let def = TectonicConfig::default();
        let structural_changed = self.plate_count_setting != def.plate_count
            || (self.continental_ratio_setting - def.continental_ratio).abs() > 1e-4
            || self.start_mode_setting != def.start_mode;
        self.plate_count_setting = def.plate_count;
        self.continental_ratio_setting = def.continental_ratio;
        self.dt_myr_setting = def.dt_myr;
        self.start_mode_setting = def.start_mode;
        self.playback_speed = PlaybackSpeed::Half;
        self.show_plate_boundaries = false;
        if structural_changed {
            self.regenerate_current_seed();
        }
    }

    /// Resets Climate, Hydrology & Brush sliders back to factory defaults and rebuilds surface.
    pub fn reset_climate_hydrology_to_default(&mut self) {
        let def_climate = ClimateConfig::default();
        let def_hydro = HydrologyConfig::default();
        let surface_changed = (self.moisture_setting - def_climate.moisture_multiplier).abs() > 1e-4
            || (self.erosion_setting - def_hydro.erosion_strength).abs() > 1e-4
            || (self.sea_level_offset_m - def_hydro.sea_level_offset_m).abs() > 1e-3
            || (self.max_lake_scale_setting - def_hydro.max_lake_scale).abs() > 1e-3;
        self.moisture_setting = def_climate.moisture_multiplier;
        self.erosion_setting = def_hydro.erosion_strength;
        self.sea_level_offset_m = def_hydro.sea_level_offset_m;
        self.max_lake_scale_setting = def_hydro.max_lake_scale;
        self.show_rivers = true;
        self.brush_radius_deg = 5.5;
        self.brush_strength = 0.55;
        if surface_changed {
            self.rebuild_surface_climate_hydrology();
        }
    }

    /// Resets visual style, projection, labels, guides, and theme settings back to defaults.
    pub fn reset_style_settings_to_default(&mut self, ctx: &egui::Context) {
        self.set_view_mode(ViewMode::Auto);
        self.set_flat_projection(FlatProjection::WebMercator);
        self.set_flat_central_meridian(0.0, false);
        self.visual_mode = VisualMode::Satellite;
        self.scientific_overlay = ScientificOverlay::TectonicPlates;
        self.country_label_mode = CountryLabelMode::LongFormal;
        self.theme = ThemeMode::Paper;
        ui::apply_theme(ctx, self.theme);
        self.show_rivers = true;
        self.show_graticule = true;
        self.show_labels = true;
        self.label_visibility = LabelVisibility::default();
        self.show_plate_boundaries = false;
        self.show_layout_guides = false;
    }

    pub fn current_project_preferences(&self) -> ProjectPreferences {
        ProjectPreferences {
            center_lat: self.camera.center_lat,
            center_lon: self.camera.center_lon,
            zoom: self.camera.zoom,
            flat_center: [self.camera.flat_center.x, self.camera.flat_center.y],
            flat_zoom: self.camera.zoom,
            view_mode_id: match self.view_mode {
                ViewMode::Auto => 0,
                ViewMode::Globe => 1,
                ViewMode::Flat => 2,
            },
            flat_projection: self.flat_projection,
            visual_mode_id: self.visual_mode.shader_id() as u8,
            scientific_overlay_id: self.scientific_overlay.shader_id() as u8,
            dark_mode: self.theme == ThemeMode::BlueprintDark,
            show_rivers: self.show_rivers,
            show_graticule: self.show_graticule,
            show_labels: self.show_labels,
            show_plate_boundaries: self.show_plate_boundaries,
            show_layout_guides: self.show_layout_guides,
            tectonic_config: self.current_tectonic_config(),
        }
    }

    /// Opens native save dialog and writes the active world + preferences to `.litho`.
    pub fn save_project_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        let default_name = format!("lithosphere_{}.litho", self.world.seed);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Lithosphere Project", &["litho"])
            .set_file_name(&default_name)
            .save_file()
        {
            self.worker_busy = true;
            self.worker_status_label = "Saving .litho...".to_string();
            let _ = self.worker_tx.send(WorkerRequest::SaveProject {
                path,
                preferences: self.current_project_preferences(),
            });
        }
    }

    /// Opens native file dialog and loads a `.litho` project file on the worker thread.
    pub fn load_project_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Lithosphere Project", &["litho"])
            .pick_file()
        {
            self.tectonics_playing = false;
            self.worker_busy = true;
            self.worker_status_label = "Loading .litho...".to_string();
            let _ = self.worker_tx.send(WorkerRequest::LoadProject { path });
        }
    }

    /// Opens native save dialog and exports a 2D projected PNG in the active visual style.
    pub fn export_projection_png_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        let width = self.export_png_width;
        let height = if self.flat_projection == FlatProjection::WebMercator {
            width
        } else {
            (width / 2).max(256)
        };
        let default_name = format!("lithosphere_{}_map.png", self.world.seed);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .set_file_name(&default_name)
            .save_file()
        {
            self.worker_busy = true;
            self.worker_status_label = format!("Exporting {width}x{height} PNG...");
            let config = ProjectionExportConfig {
                projection: self.flat_projection,
                style: self.visual_mode.to_export_style(self.scientific_overlay),
                width,
                height,
                include_rivers: self.show_rivers,
                show_plate_boundaries: self.show_plate_boundaries,
                dark_background: self.theme == ThemeMode::BlueprintDark,
                central_meridian_rad: self.flat_central_meridian_rad,
            };
            let _ = self.worker_tx.send(WorkerRequest::ExportProjectionPng {
                path,
                config,
                sea_level_offset_m: self.sea_level_offset_m,
            });
        }
    }

    /// Opens native save dialog and exports a plain white (`#FFFFFF`) high-res PNG with crisp
    /// watertight `#000000` black water/land outlines (oceans, inner seas, islands & lakes)
    /// synchronized to the active `sea_level_offset_m`.
    pub fn export_blank_outline_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        let width = self.export_outline_width;
        let height = if self.flat_projection == FlatProjection::WebMercator {
            width
        } else {
            (width / 2).max(256)
        };
        let default_name = format!("lithosphere_{}_outline_{}px.png", self.world.seed, width);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .set_file_name(&default_name)
            .save_file()
        {
            self.worker_busy = true;
            self.worker_status_label = format!("Exporting {width}x{height} outline...");
            let config = ProjectionExportConfig {
                projection: self.flat_projection,
                style: ExportVisualStyle::BlankOutline(self.export_outline_layers),
                width,
                height,
                include_rivers: self.export_outline_rivers,
                show_plate_boundaries: self.export_outline_layers.plate_boundaries,
                dark_background: false,
                central_meridian_rad: self.flat_central_meridian_rad,
            };
            let _ = self.worker_tx.send(WorkerRequest::ExportProjectionPng {
                path,
                config,
                sea_level_offset_m: self.sea_level_offset_m,
            });
        }
    }

    /// Opens native save dialog and exports a layered vector SVG atlas.
    pub fn export_vector_svg_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        let default_name = format!("lithosphere_{}_atlas.svg", self.world.seed);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("SVG Vector Atlas", &["svg"])
            .set_file_name(&default_name)
            .save_file()
        {
            self.worker_busy = true;
            self.worker_status_label = "Exporting SVG vector atlas...".to_string();
            let _ = self.worker_tx.send(WorkerRequest::ExportVectorSvg {
                path,
                projection: self.flat_projection,
                central_meridian_rad: self.flat_central_meridian_rad,
                include_rivers: self.show_rivers,
                include_labels: self.show_labels,
            });
        }
    }

    /// Opens native save dialog and exports an RFC 7946 GeoJSON GIS file.
    pub fn export_geojson_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        let default_name = format!("lithosphere_{}_gis.geojson", self.world.seed);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("GeoJSON GIS", &["geojson", "json"])
            .set_file_name(&default_name)
            .save_file()
        {
            self.worker_busy = true;
            self.worker_status_label = "Exporting GeoJSON GIS...".to_string();
            let _ = self.worker_tx.send(WorkerRequest::ExportGeoJson { path });
        }
    }

    /// Opens native save dialog and exports a 16-bit grayscale equirectangular heightmap PNG.
    pub fn export_heightmap_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        let width = self.export_heightmap_width;
        let height = (width / 2).max(256);
        let default_name = format!("lithosphere_{}_heightmap_16bit.png", self.world.seed);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("16-bit PNG Heightmap", &["png"])
            .set_file_name(&default_name)
            .save_file()
        {
            self.worker_busy = true;
            self.worker_status_label = format!("Exporting 16-bit {width}x{height}...");
            let _ = self.worker_tx.send(WorkerRequest::ExportHeightmap {
                path,
                width,
                height,
                central_meridian_rad: self.flat_central_meridian_rad,
            });
        }
    }

    /// Opens native folder picker and exports Web Mercator (`EPSG:3857`) XYZ slippy tiles.
    pub fn export_xyz_tiles_dialog(&mut self) {
        if self.worker_busy {
            return;
        }
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Select Output Folder for EPSG:3857 XYZ Tiles")
            .pick_folder()
        {
            self.worker_busy = true;
            self.worker_status_label = "Exporting XYZ tiles...".to_string();
            let config = XyzTileExportConfig {
                style: self.visual_mode.to_export_style(self.scientific_overlay),
                min_zoom: 0,
                max_zoom: self.export_tile_max_zoom,
                tile_size: self.export_tile_size,
                include_rivers: self.show_rivers,
                show_plate_boundaries: self.show_plate_boundaries,
                central_meridian_rad: self.flat_central_meridian_rad,
            };
            let _ = self
                .worker_tx
                .send(WorkerRequest::ExportXyzTiles { dir, config });
        }
    }

    fn dispatch_world_rebuild(&mut self, seed: u64) {
        self.dirty.mark_tectonics_dirty();
        self.worker_busy = true;
        self.worker_status_label = match self.start_mode_setting {
            WorldStartMode::Mature60Myr => "Simulating tectonics (0 / 60 Myr)...".to_string(),
            WorldStartMode::Fresh0Myr => "Generating world...".to_string(),
        };
        let _ = self.worker_tx.send(WorkerRequest::RebuildWorld {
            seed,
            config: self.current_tectonic_config(),
            climate: self.current_climate_config(),
            hydrology: self.current_hydrology_config(),
        });
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.worker_rx.try_recv() {
            match msg {
                WorkerResponse::WorldUpdated { world, mesh } => {
                    self.world = *world;
                    self.wind_system.rebuild_lut(&self.world);
                    self.current_system.rebuild_lut(&self.world);
                    self.pending_gpu_mesh = Some(mesh);
                    self.dirty = DirtyStages::all_clean();
                    self.worker_busy = false;
                }
                WorkerResponse::MeshRebuilt {
                    mesh,
                    central_meridian_rad,
                } => {
                    self.pending_gpu_mesh = Some(mesh);
                    self.gpu_central_meridian_rad = central_meridian_rad;
                }
                WorkerResponse::ProjectLoaded {
                    world,
                    preferences,
                    mesh,
                } => {
                    self.world = *world;
                    self.wind_system.rebuild_lut(&self.world);
                    self.current_system.rebuild_lut(&self.world);
                    self.seed_input = self.world.seed.to_string();
                    self.moisture_setting = self.world.climate_config.moisture_multiplier;
                    self.erosion_setting = self.world.hydrology_config.erosion_strength;
                    self.sea_level_offset_m = self.world.hydrology_config.sea_level_offset_m;
                    self.max_lake_scale_setting = self.world.hydrology_config.max_lake_scale;
                    self.plate_count_setting = preferences.tectonic_config.plate_count;
                    self.continental_ratio_setting = preferences.tectonic_config.continental_ratio;
                    self.dt_myr_setting = preferences.tectonic_config.dt_myr;
                    self.start_mode_setting = preferences.tectonic_config.start_mode;
                    self.camera.center_lat = preferences.center_lat;
                    self.camera.target_lat = preferences.center_lat;
                    self.camera.center_lon = preferences.center_lon;
                    self.camera.target_lon = preferences.center_lon;
                    self.camera.zoom = preferences.zoom;
                    self.camera.target_zoom = preferences.zoom;
                    self.camera.flat_center = glam::Vec2::from_array(preferences.flat_center);
                    self.camera.target_flat_center = self.camera.flat_center;
                    self.view_mode = match preferences.view_mode_id {
                        1 => ViewMode::Globe,
                        2 => ViewMode::Flat,
                        _ => ViewMode::Auto,
                    };
                    self.flat_projection = preferences.flat_projection;
                    self.visual_mode = VisualMode::from_id(preferences.visual_mode_id);
                    self.scientific_overlay =
                        ScientificOverlay::from_id(preferences.scientific_overlay_id);
                    self.theme = if preferences.dark_mode {
                        ThemeMode::BlueprintDark
                    } else {
                        ThemeMode::Paper
                    };
                    ui::apply_theme(ctx, self.theme);
                    self.show_rivers = preferences.show_rivers;
                    self.show_graticule = preferences.show_graticule;
                    self.show_labels = preferences.show_labels;
                    self.show_plate_boundaries = preferences.show_plate_boundaries;
                    self.show_layout_guides = preferences.show_layout_guides;
                    self.pending_gpu_mesh = Some(mesh);
                    self.dirty = DirtyStages::all_clean();
                    self.worker_busy = false;
                    self.status_toast = Some((
                        format!("Loaded project (seed {})", self.world.seed),
                        false,
                        Instant::now(),
                    ));
                }
                WorkerResponse::StatusProgress(label) => {
                    self.worker_status_label = label;
                }
                WorkerResponse::TaskCompleted(msg) => {
                    self.worker_busy = false;
                    self.status_toast = Some((msg, false, Instant::now()));
                }
                WorkerResponse::TaskFailed(err) => {
                    self.worker_busy = false;
                    self.status_toast = Some((err, true, Instant::now()));
                }
            }
        }
    }
}

impl eframe::App for LithosphereApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        ThemePalette::for_mode(self.theme)
            .viewport_bg
            .to_normalized_gamma_f32()
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker(&ctx);

        // Escape key always returns smoothly from any paint brush back to Navigate mode.
        if self.brush_tool.is_paint_mode() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.brush_tool = PaintBrushTool::Navigate;
        }

        // Global workspace shortcuts (disabled while typing inside any text input).
        if !ctx.egui_wants_keyboard_input() {
            ctx.input(|i| {
                if i.key_pressed(egui::Key::Num1) {
                    self.active_stage = ActiveStage::Planet;
                    self.inspector_open = true;
                } else if i.key_pressed(egui::Key::Num2) {
                    self.active_stage = ActiveStage::Sculpt;
                    self.inspector_open = true;
                } else if i.key_pressed(egui::Key::Num3) {
                    self.active_stage = ActiveStage::Climate;
                    self.inspector_open = true;
                } else if i.key_pressed(egui::Key::Num4) {
                    self.active_stage = ActiveStage::Export;
                    self.inspector_open = true;
                } else if i.key_pressed(egui::Key::Space)
                    && !self.world.tectonics.frozen
                    && (self.active_stage == ActiveStage::Planet || self.tectonics_playing)
                {
                    self.tectonics_playing = !self.tectonics_playing;
                }
            });
        }

        // Drive continuous live tectonics playback cleanly on the background worker thread.
        if self.tectonics_playing && !self.world.tectonics.frozen {
            if !self.worker_busy
                && self.last_play_dispatch.elapsed().as_millis()
                    >= self.playback_speed.tick_interval_ms()
            {
                self.step_tectonics_once(self.dt_myr_setting);
            }
            ctx.request_repaint_after(Duration::from_millis(16));
        }

        let palette = ThemePalette::for_mode(self.theme);

        // 1. Compact Top Studio Bar (File I/O, Map Style, Overlays, Theme).
        ui::show_top_bar(ui, self, palette);

        // 2. Unified Collapsible Studio Sidebar with Labeled Workspace Tabs.
        ui::show_inspector(ui, self, palette);

        // 3. Central 3D Globe / 2D Flat Viewport.
        let mut viewport_rect = egui::Rect::NOTHING;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(palette.viewport_bg))
            .show(ui, |ui| {
                viewport_rect = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(viewport_rect, Sense::click_and_drag());

                if self.show_layout_guides {
                    paint_drafting_backdrop(ui.painter(), viewport_rect, palette);
                }

                let dt = ctx.input(|i| i.unstable_dt).clamp(1.0 / 240.0, 0.05);
                let paint_active = self.brush_tool.is_paint_mode();

                // Update cursor raycast telemetry first so painting has the exact hit surface point.
                let pointer_pos = ctx
                    .input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos()));
                self.cursor_telemetry = if response.hovered() || response.dragged() {
                    pointer_pos.and_then(|pos| {
                        raycast_viewport(
                            &self.camera,
                            self.view_mode,
                            self.flat_projection,
                            self.gpu_central_meridian_rad,
                            viewport_rect,
                            pos,
                            &self.world,
                        )
                    })
                } else {
                    None
                };

                // Camera navigation:
                // - In Navigate mode: Primary (Left) drag or Right/Middle drag orbits/pans.
                // - In Paint mode: Primary (Left) drag paints; Right/Middle drag orbits/pans!
                let camera_drag_btn = if paint_active {
                    response.dragged_by(PointerButton::Secondary)
                        || response.dragged_by(PointerButton::Middle)
                } else {
                    response.dragged_by(PointerButton::Primary)
                        || response.dragged_by(PointerButton::Secondary)
                        || response.dragged_by(PointerButton::Middle)
                };

                if (!paint_active && response.drag_started_by(PointerButton::Primary))
                    || response.drag_started_by(PointerButton::Secondary)
                    || response.drag_started_by(PointerButton::Middle)
                {
                    self.camera.cancel_inertia();
                }

                if camera_drag_btn {
                    let delta = response.drag_delta();
                    self.camera.drag(
                        (delta.x, delta.y),
                        (viewport_rect.width(), viewport_rect.height()),
                        dt,
                        self.view_mode,
                        self.flat_projection,
                    );
                }

                if !paint_active
                    && self.transect.active
                    && response.clicked_by(PointerButton::Primary)
                    && let Some(hit) = self.cursor_telemetry
                {
                    self.transect
                        .handle_click(hit.surface_pos, &self.world, self.sea_level_offset_m);
                } else if !paint_active && response.double_clicked_by(PointerButton::Primary) {
                    self.camera.reset_for_mode(self.view_mode);
                }

                // Interactive Hybrid Paint Brush strokes (3D Globe & 2D Flat projections!).
                if paint_active {
                    let started = response.drag_started_by(PointerButton::Primary)
                        || response.clicked_by(PointerButton::Primary);
                    let dragging = response.dragged_by(PointerButton::Primary);

                    if started && let Some(hit) = self.cursor_telemetry {
                        self.flatten_target_m = hit.elevation_m;
                    }

                    if (started || dragging)
                        && let Some(hit) = self.cursor_telemetry
                        && (started || self.last_paint_stamp.elapsed().as_millis() >= 45)
                        && !self.worker_busy
                    {
                        self.tectonics_playing = false;
                        self.last_paint_stamp = Instant::now();
                        self.stroke_needs_surface_rebuild = true;
                        self.worker_busy = true;
                        self.worker_status_label = "Sculpting...".to_string();
                        let _ = self.worker_tx.send(WorkerRequest::PaintStamp {
                            center: hit.surface_pos,
                            tool: self.brush_tool,
                            radius_rad: self.brush_radius_deg.to_radians(),
                            strength: self.brush_strength,
                            flatten_target_m: self.flatten_target_m,
                        });
                    }

                    // Once the user releases a paint stroke, re-run Climate + Two-Pass Hydrology
                    // so rain shadows, lakes, and vector rivers adapt automatically!
                    if (response.drag_stopped_by(PointerButton::Primary)
                        || response.clicked_by(PointerButton::Primary))
                        && self.stroke_needs_surface_rebuild
                    {
                        self.stroke_needs_surface_rebuild = false;
                        self.rebuild_surface_climate_hydrology();
                    }
                }

                if response.hovered() {
                    let (scroll_y, pinch) =
                        ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                    if scroll_y.abs() > 0.01 {
                        self.camera.zoom_by(scroll_y * 0.0055);
                    }
                    if (pinch - 1.0).abs() > 1e-4 {
                        self.camera.zoom_by((pinch - 1.0) * 2.5);
                    }
                }

                let camera_moving =
                    self.camera
                        .update(dt, camera_drag_btn, self.view_mode, self.flat_projection);
                if camera_moving || self.worker_busy {
                    ctx.request_repaint();
                }

                // Build unified Phase 4 shader uniforms (shared by planet.wgsl & lines.wgsl).
                let aspect = (viewport_rect.width() / viewport_rect.height().max(1.0)).max(0.05);
                let view_proj = self.camera.view_proj_matrix(aspect);
                let eye = self.camera.eye_pos();
                let morph_t = self.camera.morph_t(self.view_mode);
                let morph_frame = self.camera.morph_tangent_frame();
                let flat_extents = self.camera.flat_half_extents(aspect, self.flat_projection);
                let ppp = ctx.pixels_per_point();

                let (hover_pos_active, hover_flat_xy) = if let Some(hit) = self.cursor_telemetry {
                    (
                        [hit.surface_pos.x, hit.surface_pos.y, hit.surface_pos.z, 1.0],
                        [hit.flat_xy.x, hit.flat_xy.y],
                    )
                } else {
                    ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0])
                };

                let uniforms = PlanetUniforms {
                    view_proj: view_proj.to_cols_array_2d(),
                    camera_pos_zoom: [eye.x, eye.y, eye.z, self.camera.zoom],
                    hover_pos_active,
                    flags: [
                        if palette.is_dark { 1.0 } else { 0.0 },
                        if self.show_layout_guides { 1.0 } else { 0.0 },
                        if self.show_graticule { 1.0 } else { 0.0 },
                        morph_t,
                    ],
                    morph_center_dir_scale: [
                        morph_frame.center_dir.x,
                        morph_frame.center_dir.y,
                        morph_frame.center_dir.z,
                        morph_frame.merc_scale,
                    ],
                    morph_east_merc_x: [
                        morph_frame.east.x,
                        morph_frame.east.y,
                        morph_frame.east.z,
                        morph_frame.merc_center.x,
                    ],
                    morph_north_merc_y: [
                        morph_frame.north.x,
                        morph_frame.north.y,
                        morph_frame.north.z,
                        morph_frame.merc_center.y,
                    ],
                    flat_camera: [
                        self.camera.flat_center.x,
                        self.camera.flat_center.y,
                        flat_extents.x,
                        flat_extents.y,
                    ],
                    proj_params: [
                        if self.view_mode == ViewMode::Flat { 1.0 } else { 0.0 },
                        self.flat_projection.shader_id() as f32,
                        hover_flat_xy[0],
                        hover_flat_xy[1],
                    ],
                    visual_params: [
                        self.visual_mode.shader_id() as f32,
                        self.sea_level_offset_m,
                        if self.show_plate_boundaries { 1.0 } else { 0.0 },
                        if self.target_is_srgb { 1.0 } else { 0.0 },
                    ],
                    brush_viewport: [
                        if paint_active {
                            self.brush_radius_deg.to_radians()
                        } else {
                            0.0
                        },
                        self.scientific_overlay.shader_id() as f32,
                        (viewport_rect.width() * ppp).max(1.0),
                        (viewport_rect.height() * ppp).max(1.0),
                    ],
                    seed_params: {
                        let h = self.world.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        [
                            (h & 0xFFFF) as f32 * 0.001,
                            ((h >> 16) & 0xFFFF) as f32 * 0.001,
                            ((h >> 32) & 0xFFFF) as f32 * 0.001,
                            self.world.physical.level as f32,
                        ]
                    },
                    frame_params: [self.gpu_central_meridian_rad, 0.0, 0.0, 0.0],
                };

                let show_winds_now = self.show_wind_streams
                    || (self.visual_mode == VisualMode::Scientific
                        && self.scientific_overlay == ScientificOverlay::WindsAndCurrents);
                let show_currents_now = self.show_ocean_currents
                    || (self.visual_mode == VisualMode::Scientific
                        && self.scientific_overlay == ScientificOverlay::OceanCurrents);
                let show_any_streams = show_winds_now || show_currents_now;

                let wind_update = if show_any_streams {
                    let mut verts = Vec::new();
                    let mut idxs = Vec::new();
                    if show_currents_now {
                        self.current_system.step(dt);
                        self.current_system.append_gpu_mesh(
                            self.gpu_central_meridian_rad,
                            &mut verts,
                            &mut idxs,
                        );
                    }
                    if show_winds_now {
                        self.wind_system.step(dt);
                        self.wind_system.append_gpu_mesh(
                            self.gpu_central_meridian_rad,
                            &mut verts,
                            &mut idxs,
                        );
                    }
                    ctx.request_repaint_after(Duration::from_millis(16));
                    Some(Arc::new((verts, idxs)))
                } else {
                    None
                };

                let mesh_update = self.pending_gpu_mesh.take();
                ui.painter().add(
                    PlanetPaintCallback {
                        uniforms,
                        mesh_update,
                        wind_update,
                        show_rivers: self.show_rivers,
                        show_winds: show_any_streams,
                    }
                    .into_paint_callback(viewport_rect),
                );

                // Phase 5: Foreground collision-culled screen-space vector labels.
                if self.show_labels {
                    labels::paint_viewport_labels(
                        ui,
                        viewport_rect,
                        &self.world.labels,
                        self.label_visibility,
                        &self.camera,
                        self.view_mode,
                        self.flat_projection,
                        self.gpu_central_meridian_rad,
                        self.visual_mode,
                        self.theme,
                    );
                }

                // Great-circle A -> B Cross-Section Transect overlay.
                crate::transect::paint_transect_overlay(
                    ui,
                    viewport_rect,
                    &self.transect,
                    &self.camera,
                    self.view_mode,
                    self.flat_projection,
                    self.gpu_central_meridian_rad,
                    palette,
                );
            });

        // 4. Responsive Zero-Overlap Floating HUD + Transect Profile Panel.
        if viewport_rect.width() > 64.0 && viewport_rect.height() > 64.0 {
            ui::show_viewport_hud(&ctx, viewport_rect, self, palette);
            crate::transect::show_transect_panel(&ctx, viewport_rect, &mut self.transect, palette);
        }
    }
}

fn paint_drafting_backdrop(painter: &egui::Painter, rect: egui::Rect, palette: ThemePalette) {
    let step = 28.0;
    let dot_color = if palette.is_dark {
        Color32::from_rgba_unmultiplied(0x4B, 0x9C, 0xE2, 48)
    } else {
        Color32::from_rgba_unmultiplied(0x18, 0x1A, 0x1C, 36)
    };

    let mut y = rect.top() + (step * 0.5);
    while y < rect.bottom() {
        let mut x = rect.left() + (step * 0.5);
        while x < rect.right() {
            painter.rect_filled(
                egui::Rect::from_center_size(Pos2::new(x, y), Vec2::splat(1.5)),
                0.0,
                dot_color,
            );
            x += step;
        }
        y += step;
    }
}

fn fnv1a_hash(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
