//! Smooth orbit/pan/zoom camera supporting 3D Globe, zoom-driven `Auto` Globe <-> Web Mercator
//! morph (`morph_t`), and locked 2D `Flat` orthographic projections.

use crate::app::ViewMode;
use glam::{Mat4, Vec2, Vec3};
use lithosphere_core::{FlatProjection, lat_lon_to_vec3};
use std::f32::consts::PI;

/// Maximum camera center latitude (radians) — stays safely inside Web Mercator's `±85.05°` limit
/// and avoids polar gimbal singularities while still letting users inspect both poles.
const MAX_LAT_RAD: f32 = 84.5 * PI / 180.0;

/// Minimum and maximum camera zoom levels (Section 6.1: Auto morph runs from zoom 3.0..5.0).
pub const MIN_ZOOM: f32 = 0.5;
pub const MAX_ZOOM: f32 = 8.5;

/// `Auto` mode morph thresholds (Section 6.1).
pub const AUTO_MORPH_START_ZOOM: f32 = 3.0;
pub const AUTO_MORPH_END_ZOOM: f32 = 5.0;

/// Tangent-plane basis at `(center_lat, center_lon)` used to unfold the 3D Globe smoothly
/// into Flat Web Mercator at the exact point the camera is looking at.
#[derive(Debug, Clone, Copy)]
pub struct MorphTangentFrame {
    pub center_dir: Vec3,
    pub east: Vec3,
    pub north: Vec3,
    pub merc_center: Vec2,
    pub merc_scale: f32,
}

/// Orbital 3D + Orthographic 2D camera tracking `(center_lat, center_lon, zoom, tilt)`
/// and flat map center `(flat_center)` with frame-rate-independent smooth inertia.
#[derive(Debug, Clone)]
pub struct GlobeCamera {
    // Smoothed spherical camera state (radians for angles).
    pub center_lat: f32,
    pub center_lon: f32,
    pub zoom: f32,
    pub tilt: f32,

    // Target spherical camera state driven by user input.
    pub target_lat: f32,
    pub target_lon: f32,
    pub target_zoom: f32,
    pub target_tilt: f32,

    // Smoothed 2D orthographic map center (radian-scale map units) for locked Flat mode.
    pub flat_center: Vec2,
    pub target_flat_center: Vec2,

    // Post-drag angular & flat panning inertia.
    vel_lat: f32,
    vel_lon: f32,
    vel_flat: Vec2,

    /// Vertical field of view in radians for perspective 3D Globe / Auto views.
    pub fov_y: f32,
}

impl Default for GlobeCamera {
    fn default() -> Self {
        let initial_lat = 20.0_f32.to_radians();
        let initial_lon = 12.0_f32.to_radians();
        let initial_zoom = 1.35;
        Self {
            center_lat: initial_lat,
            center_lon: initial_lon,
            zoom: initial_zoom,
            tilt: 0.0,
            target_lat: initial_lat,
            target_lon: initial_lon,
            target_zoom: initial_zoom,
            target_tilt: 0.0,
            flat_center: Vec2::ZERO,
            target_flat_center: Vec2::ZERO,
            vel_lat: 0.0,
            vel_lon: 0.0,
            vel_flat: Vec2::ZERO,
            fov_y: 40.0_f32.to_radians(),
        }
    }
}

impl GlobeCamera {
    /// Computes the current Globe <-> Flat morph factor `morph_t in [0.0, 1.0]` per Section 6.1:
    /// - `Auto`: `0.0` for `zoom <= 3.0`, smoothsteps `0.0 -> 1.0` across `3.0..5.0`, `1.0` for `zoom >= 5.0`.
    /// - `Globe`: locked to `0.0`.
    /// - `Flat`: locked to `1.0`.
    pub fn morph_t(&self, view_mode: ViewMode) -> f32 {
        match view_mode {
            ViewMode::Globe => 0.0,
            ViewMode::Flat => 1.0,
            ViewMode::Auto => smoothstep(AUTO_MORPH_START_ZOOM, AUTO_MORPH_END_ZOOM, self.zoom),
        }
    }

    /// Returns the local tangent-plane basis at `(center_lat, center_lon)` for seamless
    /// `Auto` mode morphing between 3D Globe and Flat Web Mercator.
    pub fn morph_tangent_frame(&self) -> MorphTangentFrame {
        let center_dir = lat_lon_to_vec3(self.center_lat, self.center_lon);
        let east = Vec3::Y.cross(center_dir).normalize_or(Vec3::X);
        let north = center_dir.cross(east).normalize_or(Vec3::Y);
        let merc_center = FlatProjection::WebMercator.forward(self.center_lat, self.center_lon);
        let merc_scale = self.center_lat.cos().max(0.08);

        MorphTangentFrame {
            center_dir,
            east,
            north,
            merc_center,
            merc_scale,
        }
    }

    /// Computes orthographic `(half_width, half_height)` in radian-scale map units for `ViewMode::Flat`.
    /// At `zoom = 1.0`, the full world map fits cleanly inside the viewport with an 8% margin.
    pub fn flat_half_extents(&self, aspect: f32, projection: FlatProjection) -> Vec2 {
        let safe_aspect = aspect.max(0.15);
        let base_half_h = projection.max_y().max(PI / safe_aspect) * 1.08;
        let half_h = base_half_h / 2.0_f32.powf(self.zoom - 1.0);
        Vec2::new(half_h * safe_aspect, half_h)
    }

    /// Applies a pointer drag delta (in logical viewport pixels) for the active `view_mode`.
    pub fn drag(
        &mut self,
        delta_px: (f32, f32),
        viewport_size: (f32, f32),
        dt: f32,
        view_mode: ViewMode,
        flat_projection: FlatProjection,
    ) {
        let (vw, vh) = viewport_size;
        if vw <= 1.0 || vh <= 1.0 {
            return;
        }

        if view_mode == ViewMode::Flat {
            let aspect = vw / vh;
            let extents = self.flat_half_extents(aspect, flat_projection);
            let dx = -delta_px.0 * (2.0 * extents.x) / vw;
            let dy = delta_px.1 * (2.0 * extents.y) / vh;
            let max_y = flat_projection.max_y();

            self.target_flat_center.x = (self.target_flat_center.x + dx).clamp(-PI, PI);
            self.target_flat_center.y = (self.target_flat_center.y + dy).clamp(-max_y, max_y);

            if dt > 1e-4 {
                let inst_v = Vec2::new(dx / dt, dy / dt);
                self.vel_flat = self.vel_flat * 0.45 + inst_v * 0.55;
            }
            return;
        }

        // 3D Globe & Auto-morph drag: match exact tangent-plane pixel scale so dragging
        // feels 1:1 from wide orbit all the way into zoomed-in Flat Web Mercator.
        let dist = self.distance_for_zoom(self.zoom);
        let visible_half_h = (dist - 1.0).max(0.02) * (self.fov_y * 0.5).tan();
        let rad_per_px = (2.0 * visible_half_h) / vh;

        let d_lat = delta_px.1 * rad_per_px;
        let cos_lat = self.center_lat.cos().max(0.18);
        let d_lon = -delta_px.0 * rad_per_px / cos_lat;

        self.target_lon = wrap_angle(self.target_lon + d_lon);
        self.target_lat = (self.target_lat + d_lat).clamp(-MAX_LAT_RAD, MAX_LAT_RAD);

        if dt > 1e-4 {
            let inst_v_lat = d_lat / dt;
            let inst_v_lon = d_lon / dt;
            self.vel_lat = self.vel_lat * 0.45 + inst_v_lat * 0.55;
            self.vel_lon = self.vel_lon * 0.45 + inst_v_lon * 0.55;
        }
    }

    /// Clears orbital and panning inertia (e.g., when grabbing the viewport again).
    pub fn cancel_inertia(&mut self) {
        self.vel_lat = 0.0;
        self.vel_lon = 0.0;
        self.vel_flat = Vec2::ZERO;
    }

    /// Adjusts the target zoom level smoothly (positive `delta` zooms in).
    pub fn zoom_by(&mut self, delta: f32) {
        self.target_zoom = (self.target_zoom + delta).clamp(MIN_ZOOM, MAX_ZOOM);
    }

    /// Syncs the flat orthographic camera when switching into `ViewMode::Flat`.
    pub fn sync_for_flat_mode(&mut self, projection: FlatProjection, central_meridian_rad: f32) {
        self.cancel_inertia();
        if self.zoom <= 2.2 {
            // Frame the entire projection cleanly when switching from wide globe view.
            self.target_flat_center = Vec2::ZERO;
            self.flat_center = Vec2::ZERO;
            self.target_zoom = 1.0;
        } else {
            let projected =
                projection.forward_centered(self.center_lat, self.center_lon, central_meridian_rad);
            self.target_flat_center = projected;
            self.flat_center = projected;
        }
    }

    /// Syncs the spherical globe center when leaving `ViewMode::Flat`.
    pub fn sync_for_globe_mode(&mut self, projection: FlatProjection, central_meridian_rad: f32) {
        self.cancel_inertia();
        if let Some((lat, lon)) = projection.inverse_centered(self.flat_center, central_meridian_rad)
        {
            self.target_lat = lat.clamp(-MAX_LAT_RAD, MAX_LAT_RAD);
            self.target_lon = wrap_angle(lon);
        }
    }

    /// Re-clamps flat panning bounds cleanly when switching between flat projections.
    pub fn clamp_flat_for_projection(&mut self, projection: FlatProjection) {
        let max_y = projection.max_y();
        self.target_flat_center.x = self.target_flat_center.x.clamp(-PI, PI);
        self.target_flat_center.y = self.target_flat_center.y.clamp(-max_y, max_y);
        self.flat_center.x = self.flat_center.x.clamp(-PI, PI);
        self.flat_center.y = self.flat_center.y.clamp(-max_y, max_y);
    }

    /// Resets the camera back to default framing for the active `view_mode`.
    pub fn reset_for_mode(&mut self, view_mode: ViewMode) {
        let def = Self::default();
        self.cancel_inertia();
        match view_mode {
            ViewMode::Flat => {
                self.target_flat_center = Vec2::ZERO;
                self.target_zoom = 1.0;
            }
            ViewMode::Auto | ViewMode::Globe => {
                self.target_lat = def.target_lat;
                self.target_lon = def.target_lon;
                self.target_zoom = def.target_zoom;
                self.target_tilt = def.target_tilt;
            }
        }
    }

    /// Advances smooth damping and inertial coasting by `dt` seconds.
    /// Returns `true` if the camera is still moving and the viewport should repaint.
    pub fn update(
        &mut self,
        dt: f32,
        is_dragging: bool,
        view_mode: ViewMode,
        flat_projection: FlatProjection,
    ) -> bool {
        let dt = dt.clamp(0.0, 0.1);
        let max_y = flat_projection.max_y();

        if !is_dragging {
            let drag_decay = (-6.5 * dt).exp();
            if view_mode == ViewMode::Flat {
                if self.vel_flat.length_squared() > 1e-8 {
                    self.target_flat_center += self.vel_flat * dt;
                    self.target_flat_center.x = self.target_flat_center.x.clamp(-PI, PI);
                    self.target_flat_center.y = self.target_flat_center.y.clamp(-max_y, max_y);
                    self.vel_flat *= drag_decay;
                    if self.vel_flat.length_squared() < 1e-8 {
                        self.vel_flat = Vec2::ZERO;
                    }
                }
            } else if self.vel_lat.abs() > 1e-4 || self.vel_lon.abs() > 1e-4 {
                self.target_lat = (self.target_lat + self.vel_lat * dt).clamp(-MAX_LAT_RAD, MAX_LAT_RAD);
                self.target_lon = wrap_angle(self.target_lon + self.vel_lon * dt);
                self.vel_lat *= drag_decay;
                self.vel_lon *= drag_decay;
                if self.vel_lat.abs() < 1e-4 {
                    self.vel_lat = 0.0;
                }
                if self.vel_lon.abs() < 1e-4 {
                    self.vel_lon = 0.0;
                }
            }
        }

        // Exponential approach toward target state (frame-rate independent).
        let follow = 1.0 - (-14.0 * dt).exp();
        let d_lat = self.target_lat - self.center_lat;
        let d_lon = shortest_angle_delta(self.center_lon, self.target_lon);
        let d_zoom = self.target_zoom - self.zoom;
        let d_tilt = self.target_tilt - self.tilt;
        let d_flat = self.target_flat_center - self.flat_center;

        self.center_lat += d_lat * follow;
        self.center_lon = wrap_angle(self.center_lon + d_lon * follow);
        self.zoom += d_zoom * follow;
        self.tilt += d_tilt * follow;
        self.flat_center += d_flat * follow;

        // Snap tiny residuals so the app idles cleanly at 0% CPU when resting.
        let moving = d_lat.abs() > 1e-5
            || d_lon.abs() > 1e-5
            || d_zoom.abs() > 1e-4
            || d_tilt.abs() > 1e-5
            || d_flat.length_squared() > 1e-8
            || self.vel_lat.abs() > 1e-4
            || self.vel_lon.abs() > 1e-4
            || self.vel_flat.length_squared() > 1e-8;

        if !moving {
            self.center_lat = self.target_lat;
            self.center_lon = self.target_lon;
            self.zoom = self.target_zoom;
            self.tilt = self.target_tilt;
            self.flat_center = self.target_flat_center;
        }

        moving
    }

    /// Maps the abstract `zoom` value to radial distance from the unit sphere's center.
    /// Always stays safely outside radius `1.0` across `MIN_ZOOM..=MAX_ZOOM`.
    pub fn distance_for_zoom(&self, zoom: f32) -> f32 {
        // zoom 0.5 -> ~4.98, zoom 1.35 -> ~3.66, zoom 3.0 -> ~1.84, zoom 5.0 -> ~1.31, zoom 8.5 -> ~1.05
        1.0 + 3.0 * 2.0_f32.powf(0.8 - zoom * 0.72)
    }

    /// Current radial camera distance from globe center.
    pub fn distance(&self) -> f32 {
        self.distance_for_zoom(self.zoom)
    }

    /// Current world-space eye position for 3D Globe / Auto perspective views.
    pub fn eye_pos(&self) -> Vec3 {
        lat_lon_to_vec3(self.center_lat, self.center_lon) * self.distance()
    }

    /// Right-handed view matrix looking at the globe center.
    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye_pos(), Vec3::ZERO, Vec3::Y)
    }

    /// Right-handed perspective projection matrix using `wgpu` NDC (`Z in [0, 1]`, Y-up).
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let safe_aspect = aspect.max(0.05);
        let dist = self.distance();
        let near = ((dist - 1.0) * 0.1).clamp(0.002, 0.25);
        let far = dist + 6.0;
        glam::camera::rh::proj::directx::perspective(self.fov_y, safe_aspect, near, far)
    }

    /// Combined `projection * view` matrix.
    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }
}

/// Standard Hermite smoothstep from `edge0` to `edge1`.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Wraps an angle in radians into `(-PI, PI]`.
fn wrap_angle(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle <= -PI {
        angle += 2.0 * PI;
    }
    angle
}

/// Shortest signed angular difference from `from` to `to` in `(-PI, PI]`.
fn shortest_angle_delta(from: f32, to: f32) -> f32 {
    wrap_angle(to - from)
}
