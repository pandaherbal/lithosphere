//! Interactive great-circle Elevation & Climate Cross-Section Transect tool (`A -> B`).
//!
//! Lets the user click two points on the 3D globe or any 2D flat projection to plot:
//! - Elevation & bathymetry profile (meters relative to sea level)
//! - Standing lake surfaces
//! - Annual rainfall (mm/yr) and mean annual temperature (°C) curves
//! - Köppen-Geiger biome color ribbon along the geodesic path

use crate::app::ViewMode;
use crate::camera::GlobeCamera;
use crate::ui::ThemePalette;
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Stroke, Vec2};
use glam::{Vec3, Vec4};
use lithosphere_core::{
    FlatProjection, KoppenBiome, World, vec3_to_lat_lon, wrap_longitude,
};
use std::f32::consts::PI;

const EARTH_RADIUS_KM: f32 = 6371.0;

#[derive(Debug, Clone, Copy)]
pub struct TransectSample {
    pub pos: Vec3,
    #[allow(dead_code)]
    pub dist_km: f32,
    pub rel_elev_m: f32,
    pub lake_depth_m: f32,
    pub rainfall_mm: f32,
    pub temp_c: f32,
    pub biome: KoppenBiome,
}

#[derive(Debug, Clone, Default)]
pub struct TransectState {
    pub active: bool,
    pub point_a: Option<Vec3>,
    pub point_b: Option<Vec3>,
    pub samples: Vec<TransectSample>,
    pub total_km: f32,
}

impl TransectState {
    pub fn clear(&mut self) {
        self.point_a = None;
        self.point_b = None;
        self.samples.clear();
        self.total_km = 0.0;
    }

    pub fn handle_click(&mut self, pos: Vec3, world: &World, sea_level: f32) {
        let p = pos.normalize_or(Vec3::X);
        if self.point_a.is_none() || (self.point_a.is_some() && self.point_b.is_some()) {
            self.point_a = Some(p);
            self.point_b = None;
            self.samples.clear();
            self.total_km = 0.0;
        } else {
            self.point_b = Some(p);
            self.resample(world, sea_level);
        }
    }

    pub fn resample(&mut self, world: &World, sea_level: f32) {
        let (Some(a), Some(b)) = (self.point_a, self.point_b) else {
            self.samples.clear();
            self.total_km = 0.0;
            return;
        };
        let dot = a.dot(b).clamp(-1.0, 1.0);
        let omega = dot.acos();
        self.total_km = omega * EARTH_RADIUS_KM;

        let count = 128usize;
        self.samples.clear();
        self.samples.reserve(count);

        for i in 0..count {
            let t = i as f32 / (count - 1) as f32;
            let pos = slerp_unit(a, b, omega, t);
            let idx = world.physical.nearest_vertex(pos) as usize;
            let elev = world.physical.elevation.get(idx).copied().unwrap_or(0.0);
            let is_lake = world.hydrology.is_lake.get(idx).copied().unwrap_or(false);
            let lake_depth_m = if is_lake {
                world.hydrology.lake_depth_m.get(idx).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let rainfall_mm = world.physical.rainfall.get(idx).copied().unwrap_or(0.0);
            let temp_c = world.physical.temperature.get(idx).copied().unwrap_or(0.0);
            let biome = KoppenBiome::from_id(world.physical.biome.get(idx).copied().unwrap_or(0));

            self.samples.push(TransectSample {
                pos,
                dist_km: t * self.total_km,
                rel_elev_m: elev - sea_level,
                lake_depth_m,
                rainfall_mm,
                temp_c,
                biome,
            });
        }
    }
}

fn slerp_unit(a: Vec3, b: Vec3, omega: f32, t: f32) -> Vec3 {
    if omega < 1e-4 {
        return a.lerp(b, t).normalize_or(a);
    }
    if (PI - omega).abs() < 1e-3 {
        let ortho = if a.y.abs() < 0.9 {
            a.cross(Vec3::Y).normalize()
        } else {
            a.cross(Vec3::X).normalize()
        };
        let ang = t * PI;
        return (a * ang.cos() + ortho * ang.sin()).normalize();
    }
    let sin_o = omega.sin();
    let w0 = ((1.0 - t) * omega).sin() / sin_o;
    let w1 = (t * omega).sin() / sin_o;
    (a * w0 + b * w1).normalize_or(a)
}

/// Projects a unit-sphere point into viewport screen coordinates (matching `labels.rs`).
#[allow(clippy::too_many_arguments)]
fn project_point(
    pos: Vec3,
    viewport_rect: Rect,
    camera: &GlobeCamera,
    view_mode: ViewMode,
    flat_projection: FlatProjection,
    central_meridian_rad: f32,
) -> Option<Pos2> {
    let aspect = (viewport_rect.width() / viewport_rect.height()).max(0.1);
    let locked_flat = view_mode == ViewMode::Flat;

    if locked_flat {
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let map_lon = wrap_longitude(lon_rad - central_meridian_rad);
        let flat_xy = flat_projection.forward(lat_rad, map_lon);
        let flat_ext = camera.flat_half_extents(aspect, flat_projection);
        let ndc_x = (flat_xy.x - camera.flat_center.x) / flat_ext.x;
        let ndc_y = (flat_xy.y - camera.flat_center.y) / flat_ext.y;
        let sx = viewport_rect.left() + (ndc_x * 0.5 + 0.5) * viewport_rect.width();
        let sy = viewport_rect.top() + (0.5 - ndc_y * 0.5) * viewport_rect.height();
        return Some(Pos2::new(sx, sy));
    }

    let morph_t = camera.morph_t(view_mode);
    let eye = camera.eye_pos();
    let view_dir = eye.normalize_or(Vec3::Z);
    let facing = pos.dot(view_dir);
    if morph_t < 0.85 && facing < 0.05 {
        return None;
    }

    let mut world_pos = pos;
    if morph_t > 0.0001 {
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let mf = camera.morph_tangent_frame();
        let p_merc = FlatProjection::WebMercator.forward(lat_rad, lon_rad);
        let raw_dlon = p_merc.x - mf.merc_center.x;
        let wrapped_dlon = raw_dlon - (2.0 * PI) * (raw_dlon / (2.0 * PI)).round();
        let dx = wrapped_dlon * mf.merc_scale;
        let dy = (p_merc.y - mf.merc_center.y) * mf.merc_scale;
        let p_tangent = mf.center_dir + mf.east * dx + mf.north * dy;
        world_pos = pos.lerp(p_tangent, morph_t);
    }

    let view_proj = camera.view_proj_matrix(aspect);
    let clip = view_proj * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    let sx = viewport_rect.left() + (ndc.x * 0.5 + 0.5) * viewport_rect.width();
    let sy = viewport_rect.top() + (0.5 - ndc.y * 0.5) * viewport_rect.height();
    Some(Pos2::new(sx, sy))
}

/// Paints the geodesic transect line and `A` / `B` pins directly onto the viewport foreground.
#[allow(clippy::too_many_arguments)]
pub fn paint_transect_overlay(
    ui: &egui::Ui,
    viewport_rect: Rect,
    state: &TransectState,
    camera: &GlobeCamera,
    view_mode: ViewMode,
    flat_projection: FlatProjection,
    central_meridian_rad: f32,
    palette: ThemePalette,
) {
    if state.point_a.is_none() {
        return;
    }
    let painter = ui.painter_at(viewport_rect);
    let max_jump_sq = (viewport_rect.width() * 0.35).powi(2);

    if state.samples.len() >= 2 {
        let mut prev: Option<Pos2> = None;
        for (i, s) in state.samples.iter().enumerate() {
            let cur = project_point(
                s.pos,
                viewport_rect,
                camera,
                view_mode,
                flat_projection,
                central_meridian_rad,
            );
            if let (Some(p0), Some(p1)) = (prev, cur) {
                if p0.distance_sq(p1) < max_jump_sq {
                    let col = if i % 2 == 0 {
                        palette.ochre
                    } else {
                        palette.ink
                    };
                    painter.line_segment([p0, p1], Stroke::new(2.5, col));
                }
            }
            prev = cur;
        }
    }

    for (label, opt_p) in [("A", state.point_a), ("B", state.point_b)] {
        if let Some(p) = opt_p {
            if let Some(sp) = project_point(
                p,
                viewport_rect,
                camera,
                view_mode,
                flat_projection,
                central_meridian_rad,
            ) {
                if viewport_rect.contains(sp) {
                    painter.circle_filled(sp, 9.0, palette.ochre);
                    painter.circle_stroke(sp, 9.0, Stroke::new(1.8, ThemePalette::ochre_ink()));
                    painter.text(
                        sp,
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(10.5),
                        ThemePalette::ochre_ink(),
                    );
                }
            }
        }
    }
}

/// Renders the Cross-Section Profile Panel when `A -> B` transect samples are present.
pub fn show_transect_panel(
    ctx: &egui::Context,
    viewport_rect: Rect,
    state: &mut TransectState,
    palette: ThemePalette,
) {
    if !state.active && state.samples.is_empty() {
        return;
    }

    let panel_w = (viewport_rect.width() - 36.0).clamp(320.0, 560.0);
    let anchor = Pos2::new(viewport_rect.center().x, viewport_rect.top() + 54.0);

    let frame = egui::Frame::new()
        .fill(palette.card)
        .stroke(palette.ink_stroke())
        .corner_radius(CornerRadius::same(6))
        .shadow(palette.hard_shadow())
        .inner_margin(Margin::symmetric(12, 8));

    egui::Area::new(egui::Id::unique("hud_transect_profile_panel"))
        .order(egui::Order::Foreground)
        .pivot(Align2::CENTER_TOP)
        .fixed_pos(anchor)
        .show(ctx, |ui| {
            frame.show(ui, |ui| {
                ui.set_width(panel_w);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("TRANSECT PROFILE")
                            .size(10.5)
                            .strong()
                            .color(palette.ink),
                    );
                    if state.samples.is_empty() {
                        let prompt = if state.point_a.is_none() {
                            "Click point A on the map"
                        } else {
                            "Point A set — click point B to plot cross-section"
                        };
                        ui.label(
                            egui::RichText::new(prompt)
                                .size(10.5)
                                .color(palette.secondary_text),
                        );
                    } else {
                        let min_e = state
                            .samples
                            .iter()
                            .map(|s| s.rel_elev_m)
                            .fold(f32::INFINITY, f32::min);
                        let max_e = state
                            .samples
                            .iter()
                            .map(|s| s.rel_elev_m)
                            .fold(f32::NEG_INFINITY, f32::max);
                        ui.label(
                            egui::RichText::new(format!(
                                "{:.0} km  ·  Min {:+.0} m  ·  Max {:+.0} m",
                                state.total_km, min_e, max_e
                            ))
                            .monospace()
                            .size(10.5)
                            .color(palette.secondary_text),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Close").clicked() {
                            state.active = false;
                            state.clear();
                        }
                        if !state.samples.is_empty() && ui.small_button("Clear").clicked() {
                            state.clear();
                        }
                    });
                });

                if state.samples.len() < 2 {
                    return;
                }

                ui.add_space(6.0);
                let chart_h = 112.0;
                let (chart_rect, _) = ui.allocate_exact_size(
                    Vec2::new(panel_w, chart_h),
                    egui::Sense::hover(),
                );
                let painter = ui.painter_at(chart_rect);

                // Background & border.
                painter.rect_filled(chart_rect, CornerRadius::same(4), palette.input);
                painter.rect_stroke(
                    chart_rect,
                    CornerRadius::same(4),
                    palette.subtle_stroke(),
                    egui::StrokeKind::Inside,
                );

                let biome_strip_h = 10.0;
                let plot = Rect::from_min_max(
                    Pos2::new(chart_rect.left() + 4.0, chart_rect.top() + 4.0),
                    Pos2::new(
                        chart_rect.right() - 4.0,
                        chart_rect.bottom() - biome_strip_h - 4.0,
                    ),
                );

                let mut min_e = 0.0_f32;
                let mut max_e = 500.0_f32;
                let mut max_rain = 1500.0_f32;
                for s in &state.samples {
                    min_e = min_e.min(s.rel_elev_m);
                    max_e = max_e.max(s.rel_elev_m);
                    max_rain = max_rain.max(s.rainfall_mm);
                }
                let span_e = (max_e - min_e).max(200.0);
                let y_for_elev = |e: f32| -> f32 {
                    let frac = ((e - min_e) / span_e).clamp(0.0, 1.0);
                    plot.bottom() - frac * plot.height()
                };
                let sea_y = y_for_elev(0.0);

                // Water band below sea level.
                if sea_y < plot.bottom() {
                    let sea_rect = Rect::from_min_max(
                        Pos2::new(plot.left(), sea_y),
                        Pos2::new(plot.right(), plot.bottom()),
                    );
                    painter.rect_filled(
                        sea_rect,
                        0.0,
                        Color32::from_rgba_unmultiplied(0x3A, 0x86, 0xC8, 52),
                    );
                }

                let n = state.samples.len();
                let mut elev_pts = Vec::with_capacity(n);
                let mut rain_pts = Vec::with_capacity(n);
                let mut temp_pts = Vec::with_capacity(n);

                for (i, s) in state.samples.iter().enumerate() {
                    let u = i as f32 / (n - 1) as f32;
                    let x = plot.left() + u * plot.width();
                    let y = y_for_elev(s.rel_elev_m);
                    elev_pts.push(Pos2::new(x, y));

                    // Fill vertical terrain column + biome ribbon segment.
                    let col_w = (plot.width() / n as f32).ceil() + 0.5;
                    let fill_col = if s.rel_elev_m <= 0.0 {
                        Color32::from_rgb(0x4E, 0x67, 0x82)
                    } else if s.rel_elev_m > 2800.0 {
                        Color32::from_rgb(0xB8, 0xAE, 0x9F)
                    } else {
                        Color32::from_rgb(0x88, 0xA6, 0x7A)
                    };
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(x, y),
                            Pos2::new((x + col_w).min(plot.right()), plot.bottom()),
                        ),
                        0.0,
                        fill_col,
                    );
                    if s.lake_depth_m > 0.5 && s.rel_elev_m > 0.0 {
                        let lake_top_y = y_for_elev(s.rel_elev_m + s.lake_depth_m);
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(x, lake_top_y),
                                Pos2::new((x + col_w).min(plot.right()), y),
                            ),
                            0.0,
                            Color32::from_rgb(0x4B, 0x9C, 0xE2),
                        );
                    }

                    // Biome ribbon along bottom.
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(x, chart_rect.bottom() - biome_strip_h - 1.0),
                            Pos2::new((x + col_w).min(plot.right()), chart_rect.bottom() - 1.0),
                        ),
                        0.0,
                        biome_color(s.biome),
                    );

                    let r_frac = (s.rainfall_mm / max_rain).clamp(0.0, 1.0);
                    rain_pts.push(Pos2::new(x, plot.bottom() - r_frac * plot.height() * 0.85));

                    let t_frac = ((s.temp_c + 25.0) / 60.0).clamp(0.0, 1.0);
                    temp_pts.push(Pos2::new(x, plot.bottom() - t_frac * plot.height() * 0.85));
                }

                // Sea-level datum line.
                painter.line_segment(
                    [Pos2::new(plot.left(), sea_y), Pos2::new(plot.right(), sea_y)],
                    Stroke::new(1.0, palette.blue),
                );
                // Rainfall (blue), Temperature (ochre), and Elevation (ink) curves.
                painter.add(egui::Shape::line(
                    rain_pts,
                    Stroke::new(1.2, Color32::from_rgba_unmultiplied(0x2B, 0x7D, 0xC9, 185)),
                ));
                painter.add(egui::Shape::line(
                    temp_pts,
                    Stroke::new(1.2, Color32::from_rgba_unmultiplied(0xE0, 0x7A, 0x2F, 185)),
                ));
                painter.add(egui::Shape::line(elev_pts, Stroke::new(1.8, palette.ink)));

                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("— Elevation")
                            .size(9.5)
                            .color(palette.ink),
                    );
                    ui.label(
                        egui::RichText::new("— Rainfall")
                            .size(9.5)
                            .color(Color32::from_rgb(0x2B, 0x7D, 0xC9)),
                    );
                    ui.label(
                        egui::RichText::new("— Temp")
                            .size(9.5)
                            .color(Color32::from_rgb(0xE0, 0x7A, 0x2F)),
                    );
                    ui.label(
                        egui::RichText::new("■ Biome Strip")
                            .size(9.5)
                            .color(palette.secondary_text),
                    );
                });
            });
        });
}

fn biome_color(b: KoppenBiome) -> Color32 {
    match b {
        KoppenBiome::Ocean => Color32::from_rgb(0x6E, 0xA8, 0xD4),
        KoppenBiome::Af => Color32::from_rgb(0x1E, 0x6F, 0x35),
        KoppenBiome::Am => Color32::from_rgb(0x34, 0x8C, 0x45),
        KoppenBiome::Aw => Color32::from_rgb(0x8E, 0xB8, 0x52),
        KoppenBiome::BWh => Color32::from_rgb(0xE5, 0xC8, 0x89),
        KoppenBiome::BWk => Color32::from_rgb(0xD4, 0xC1, 0x9B),
        KoppenBiome::BSh => Color32::from_rgb(0xD6, 0xB8, 0x6F),
        KoppenBiome::BSk => Color32::from_rgb(0xBD, 0xC4, 0x7A),
        KoppenBiome::Csa => Color32::from_rgb(0xA4, 0xB8, 0x5D),
        KoppenBiome::Cfa => Color32::from_rgb(0x52, 0x96, 0x4E),
        KoppenBiome::Cfb => Color32::from_rgb(0x47, 0x8A, 0x5B),
        KoppenBiome::Dfa => Color32::from_rgb(0x62, 0x94, 0x68),
        KoppenBiome::Dfb => Color32::from_rgb(0x4D, 0x82, 0x63),
        KoppenBiome::Dfc => Color32::from_rgb(0x35, 0x66, 0x58),
        KoppenBiome::ET => Color32::from_rgb(0x9C, 0xA6, 0x95),
        KoppenBiome::EF => Color32::from_rgb(0xE6, 0xEF, 0xF5),
        KoppenBiome::Montane => Color32::from_rgb(0x8E, 0x84, 0x7A),
    }
}
