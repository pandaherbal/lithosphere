//! Top-level desktop application state, background worker bridge, viewport interaction,
//! and `eframe::App` implementation.

use crate::camera::GlobeCamera;
use crate::renderer::{PlanetGpuResources, PlanetPaintCallback, PlanetUniforms};
use crate::tools::{CursorTelemetry, raycast_viewport};
use crate::ui::{self, ThemePalette};
use crossbeam_channel::{Receiver, Sender};
use eframe::egui::{self, Color32, PointerButton, Pos2, Sense, Vec2};
use lithosphere_core::{DirtyStages, FlatProjection, PoliticalEra, World};

/// Default deterministic seed for initial startup.
const INITIAL_SEED: u64 = 2026_0101;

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

/// The 4 primary studio workflow stages on the left rail (Section 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveStage {
    Tectonics,
    TerrainClimate,
    WorldEra,
    StyleExport,
}

impl ActiveStage {
    pub const ALL: [Self; 4] = [
        Self::Tectonics,
        Self::TerrainClimate,
        Self::WorldEra,
        Self::StyleExport,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::Tectonics => "Tectonics",
            Self::TerrainClimate => "Terrain & Climate",
            Self::WorldEra => "World & Era",
            Self::StyleExport => "Style & Export",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::Tectonics => "Plates, Wilson cycle & seed",
            Self::TerrainClimate => "Elevation, climate & rivers",
            Self::WorldEra => "Cultures, eras & polities",
            Self::StyleExport => "Projections, style & output",
        }
    }

    pub const fn tooltip(self) -> &'static str {
        match self {
            Self::Tectonics => "Tectonics (click active icon to collapse)",
            Self::TerrainClimate => "Terrain & Climate",
            Self::WorldEra => "World & Era",
            Self::StyleExport => "Style & Export",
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
    pub const fn label(self) -> &'static str {
        match self {
            Self::GoogleMaps => "Google Maps Style",
            Self::TopographicAtlas => "Topographic Atlas",
            Self::Satellite => "Earth-like Satellite",
            Self::Scientific => "Scientific Overlays",
        }
    }
}

/// Country label display format (Section 5.6 — defaults to `Long (Formal)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountryLabelMode {
    LongFormal,
    Short,
}

enum WorkerRequest {
    RebuildWorld { seed: u64 },
}

enum WorkerResponse {
    WorldReady(Box<World>),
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
    pub show_borders: bool,
    pub show_labels: bool,
    pub view_mode: ViewMode,
    pub flat_projection: FlatProjection,
    pub visual_mode: VisualMode,
    pub country_label_mode: CountryLabelMode,

    // Stage control state
    pub seed_input: String,
    pub tectonics_playing: bool,
    pub plate_count_setting: u8,
    pub continental_ratio_setting: f32,
    pub dt_myr_setting: f32,
    pub moisture_setting: f32,
    pub erosion_setting: f32,
    pub sea_level_offset_m: f32,
    pub selected_era: PoliticalEra,
    pub max_countries: u16,
    pub bordergore: f32,

    // Non-blocking background simulation worker channels (Section 2 & 8)
    worker_tx: Sender<WorkerRequest>,
    worker_rx: Receiver<WorkerResponse>,
    pub worker_busy: bool,
}

impl LithosphereApp {
    /// Initializes the Level-6 world, compiles the `wgpu` planet pipeline,
    /// spawns the background simulation worker, and configures the Ink & Paper theme.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let world = World::new(INITIAL_SEED);

        // Apply the default Warm Drafting Paper theme immediately on startup.
        ui::apply_theme(&cc.egui_ctx, ThemeMode::Paper);

        // Initialize the wgpu planet rendering pipeline on eframe's shared RenderState.
        if let Some(render_state) = &cc.wgpu_render_state {
            PlanetGpuResources::initialize(render_state, &world.physical);
        }

        // Background worker thread keeps world rebuilds and future physics off the UI thread.
        let (worker_tx, req_rx) = crossbeam_channel::unbounded::<WorkerRequest>();
        let (resp_tx, worker_rx) = crossbeam_channel::unbounded::<WorkerResponse>();
        let repaint_ctx = cc.egui_ctx.clone();

        std::thread::Builder::new()
            .name("lithosphere-sim-worker".to_string())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    match req {
                        WorkerRequest::RebuildWorld { seed } => {
                            let rebuilt = World::new(seed);
                            let _ = resp_tx.send(WorkerResponse::WorldReady(Box::new(rebuilt)));
                            repaint_ctx.request_repaint();
                        }
                    }
                }
            })
            .expect("Failed to spawn lithosphere simulation worker thread");

        Self {
            seed_input: world.seed.to_string(),
            world,
            dirty: DirtyStages::all_clean(),
            camera: GlobeCamera::default(),
            cursor_telemetry: None,
            theme: ThemeMode::Paper,
            active_stage: ActiveStage::Tectonics,
            inspector_open: true,
            show_layout_guides: false,
            show_graticule: true,
            show_borders: true,
            show_labels: true,
            // Section 6.1: `Auto` is the default view mode (3D Globe <= 3.0, morph 3..5, Flat Mercator >= 5.0).
            view_mode: ViewMode::Auto,
            flat_projection: FlatProjection::WebMercator,
            visual_mode: VisualMode::GoogleMaps,
            country_label_mode: CountryLabelMode::LongFormal,
            tectonics_playing: false,
            plate_count_setting: 18,
            continental_ratio_setting: 0.32,
            dt_myr_setting: 5.0,
            moisture_setting: 1.0,
            erosion_setting: 0.45,
            sea_level_offset_m: 0.0,
            selected_era: PoliticalEra::Uninhabited,
            max_countries: PoliticalEra::Uninhabited.default_max_countries(),
            bordergore: 0.2,
            worker_tx,
            worker_rx,
            worker_busy: false,
        }
    }

    /// Switches between `Auto`, `Globe`, and `Flat` while syncing the camera focal point cleanly.
    pub fn set_view_mode(&mut self, next_mode: ViewMode) {
        if self.view_mode == next_mode {
            return;
        }
        let prev = self.view_mode;
        self.view_mode = next_mode;

        if next_mode == ViewMode::Flat && prev != ViewMode::Flat {
            self.camera.sync_for_flat_mode(self.flat_projection);
        } else if prev == ViewMode::Flat && next_mode != ViewMode::Flat {
            self.camera.sync_for_globe_mode(self.flat_projection);
        }
    }

    /// Switches the active live 2D flat projection (Mercator, Equirectangular, Robinson, Mollweide).
    pub fn set_flat_projection(&mut self, proj: FlatProjection) {
        if self.flat_projection == proj {
            return;
        }
        // Preserve geographic center across projection switches when valid.
        let prev_geo = self.flat_projection.inverse(self.camera.flat_center);
        self.flat_projection = proj;
        if let Some((lat, lon)) = prev_geo {
            let new_xy = proj.forward(lat, lon);
            self.camera.target_flat_center = new_xy;
            self.camera.flat_center = new_xy;
        }
        self.camera.clamp_flat_for_projection(proj);
    }

    /// Deterministically advances to a new seed and rebuilds the world on the worker thread.
    pub fn randomize_seed(&mut self) {
        let next = World::next_deterministic_seed(self.world.seed);
        self.seed_input = next.to_string();
        self.dispatch_world_rebuild(next);
    }

    /// Parses the user's seed text input (or hashes arbitrary text deterministically).
    pub fn apply_seed_from_input(&mut self) {
        let trimmed = self.seed_input.trim();
        let parsed = trimmed.parse::<u64>().unwrap_or_else(|_| fnv1a_hash(trimmed));
        self.seed_input = parsed.to_string();
        self.dispatch_world_rebuild(parsed);
    }

    fn dispatch_world_rebuild(&mut self, seed: u64) {
        self.dirty.mark_tectonics_dirty();
        self.worker_busy = true;
        let _ = self.worker_tx.send(WorkerRequest::RebuildWorld { seed });
    }

    fn poll_worker(&mut self) {
        while let Ok(msg) = self.worker_rx.try_recv() {
            match msg {
                WorkerResponse::WorldReady(world) => {
                    self.world = *world;
                    self.dirty = DirtyStages::all_clean();
                    self.worker_busy = false;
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
        self.poll_worker();

        let ctx = ui.ctx().clone();
        let palette = ThemePalette::for_mode(self.theme);

        // 1. Left Stage Rail (48px fixed).
        ui::show_stage_rail(ui, self, palette);

        // 2. Collapsible Stage Inspector (276px).
        ui::show_inspector(ui, self, palette);

        // 3. Central 3D Globe / 2D Flat Viewport (takes ~85% of window area).
        let mut viewport_rect = egui::Rect::NOTHING;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(palette.viewport_bg))
            .show(ui, |ui| {
                viewport_rect = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(viewport_rect, Sense::click_and_drag());

                // Optional drafting dot-grid backdrop behind the globe/map when Layout Guides are on.
                if self.show_layout_guides {
                    paint_drafting_backdrop(ui.painter(), viewport_rect, palette);
                }

                let dt = ctx.input(|i| i.unstable_dt).clamp(1.0 / 240.0, 0.05);

                // Smooth orbit/pan drag & double-click camera reset.
                if response.drag_started_by(PointerButton::Primary) {
                    self.camera.cancel_inertia();
                }
                let is_dragging = response.dragged_by(PointerButton::Primary);
                if is_dragging {
                    let delta = response.drag_delta();
                    self.camera.drag(
                        (delta.x, delta.y),
                        (viewport_rect.width(), viewport_rect.height()),
                        dt,
                        self.view_mode,
                        self.flat_projection,
                    );
                }
                if response.double_clicked_by(PointerButton::Primary) {
                    self.camera.reset_for_mode(self.view_mode);
                }

                // Smooth scroll wheel / trackpad pinch zoom when hovering the viewport.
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

                // Advance smooth inertia and request continuous repaint only while moving.
                let camera_moving =
                    self.camera
                        .update(dt, is_dragging, self.view_mode, self.flat_projection);
                if camera_moving || self.worker_busy {
                    ctx.request_repaint();
                }

                // Cursor raycast / 2D inverse projection telemetry (ignores HUD pill areas).
                self.cursor_telemetry = if response.hovered() {
                    ctx.input(|i| i.pointer.hover_pos()).and_then(|pos| {
                        raycast_viewport(
                            &self.camera,
                            self.view_mode,
                            self.flat_projection,
                            viewport_rect,
                            pos,
                            &self.world,
                        )
                    })
                } else {
                    None
                };

                // Build unified Phase 2 shader uniforms for 3D Globe, Auto morph, or Flat 2D.
                let aspect = (viewport_rect.width() / viewport_rect.height().max(1.0)).max(0.05);
                let view_proj = self.camera.view_proj_matrix(aspect);
                let eye = self.camera.eye_pos();
                let morph_t = self.camera.morph_t(self.view_mode);
                let morph_frame = self.camera.morph_tangent_frame();
                let flat_extents = self.camera.flat_half_extents(aspect, self.flat_projection);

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
                };

                ui.painter()
                    .add(PlanetPaintCallback { uniforms }.into_paint_callback(viewport_rect));
            });

        // 4. Responsive Zero-Overlap Floating HUD (anchored inside viewport_rect).
        if viewport_rect.width() > 64.0 && viewport_rect.height() > 64.0 {
            ui::show_viewport_hud(&ctx, viewport_rect, self, palette);
        }
    }
}

/// Paints a subtle cartographic drafting dot grid onto the viewport background
/// when `Layout Guides` is toggled on.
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

/// Deterministic 64-bit FNV-1a hash for non-numeric world seed strings.
fn fnv1a_hash(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
