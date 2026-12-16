//! Screen-space cartographic vector labels rendered on `egui`'s foreground `Painter`
//! across 3D Globe, smooth Auto Morph, and all 4 Flat Projections (ARCHITECTURE.md §6.3).
//!
//! Features:
//! - Exact projection alignment with `planet.wgsl` and `lines.wgsl`
//! - 3D far-side backface culling (`dot(pos, view_dir) < 0.14`)
//! - Zoom-based visibility thresholds per feature importance
//! - Priority-sorted 2D bounding-box collision culling so labels never overlap
//! - Crisp cartographic text halos legible across Google Maps, Topographic, Satellite & Scientific modes

use crate::app::{ThemeMode, ViewMode, VisualMode};
use crate::camera::GlobeCamera;
use eframe::egui::{self, Align2, Color32, FontFamily, FontId, Pos2, Rect, Vec2};
use glam::{Vec3, Vec4};
use lithosphere_core::{FlatProjection, LabelCategory, MapLabel};
use std::f32::consts::PI;

/// Per-category visibility toggles for viewport labels (Country & City activate in Phase 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabelVisibility {
    pub oceans: bool,
    pub continents: bool,
    pub seas_and_lakes: bool,
    pub rivers: bool,
    pub volcanoes: bool,
    pub mountain_ranges: bool,
    pub deserts_and_plateaus: bool,
    pub bays_and_straits: bool,
    pub islands_and_peninsulas: bool,
    pub countries: bool,
    pub cities: bool,
}

impl Default for LabelVisibility {
    fn default() -> Self {
        Self {
            oceans: true,
            continents: true,
            seas_and_lakes: true,
            rivers: true,
            volcanoes: true,
            mountain_ranges: true,
            deserts_and_plateaus: true,
            bays_and_straits: true,
            islands_and_peninsulas: true,
            countries: true,
            cities: true,
        }
    }
}

impl LabelVisibility {
    pub const fn allows(self, cat: LabelCategory) -> bool {
        match cat {
            LabelCategory::Ocean => self.oceans,
            LabelCategory::Continent => self.continents,
            LabelCategory::SeaOrLake => self.seas_and_lakes,
            LabelCategory::River => self.rivers,
            LabelCategory::Volcano => self.volcanoes,
            LabelCategory::MountainRange => self.mountain_ranges,
            LabelCategory::DesertOrPlateau => self.deserts_and_plateaus,
            LabelCategory::BayOrStrait => self.bays_and_straits,
            LabelCategory::IslandOrPeninsula => self.islands_and_peninsulas,
            LabelCategory::Country => self.countries,
            LabelCategory::City => self.cities,
        }
    }
}

/// Projects and renders collision-culled cartographic labels onto the viewport foreground.
#[allow(clippy::too_many_arguments)]
pub fn paint_viewport_labels(
    ui: &egui::Ui,
    viewport_rect: Rect,
    labels: &[MapLabel],
    visibility: LabelVisibility,
    camera: &GlobeCamera,
    view_mode: ViewMode,
    flat_projection: FlatProjection,
    central_meridian_rad: f32,
    visual_mode: VisualMode,
    theme: ThemeMode,
) {
    if labels.is_empty() || viewport_rect.width() <= 1.0 || viewport_rect.height() <= 1.0 {
        return;
    }

    let painter = ui.painter_at(viewport_rect);
    let aspect = (viewport_rect.width() / viewport_rect.height()).max(0.1);
    let morph_t = camera.morph_t(view_mode);
    let locked_flat = view_mode == ViewMode::Flat;
    let active_zoom = camera.zoom;

    let view_proj = camera.view_proj_matrix(aspect);
    let eye = camera.eye_pos();
    let mf = camera.morph_tangent_frame();
    let flat_ext = camera.flat_half_extents(aspect, flat_projection);

    let is_dark_surface = visual_mode == VisualMode::Satellite || theme == ThemeMode::BlueprintDark;

    // Collision-culling ledger of already-placed label rects (padded slightly for breathing room).
    let mut placed_rects: Vec<Rect> = Vec::with_capacity(64);
    let inner_bounds = viewport_rect.shrink2(Vec2::new(18.0, 28.0));

    for lbl in labels {
        if !visibility.allows(lbl.category) {
            continue;
        }
        if active_zoom < lbl.min_zoom {
            continue;
        }

        // Smooth fade-in over a 0.45x zoom band above `min_zoom`.
        let zoom_alpha = ((active_zoom - lbl.min_zoom) / 0.45).clamp(0.0, 1.0);
        if zoom_alpha < 0.05 {
            continue;
        }

        // Project 3D/2D unit-sphere anchor into viewport screen coordinates.
        let Some((screen_pos, limb_alpha)) = project_label_to_screen(
            lbl,
            viewport_rect,
            locked_flat,
            flat_projection,
            central_meridian_rad,
            morph_t,
            view_proj,
            eye,
            mf.center_dir,
            mf.east,
            mf.north,
            mf.merc_center,
            mf.merc_scale,
            camera.flat_center,
            flat_ext.x,
            flat_ext.y,
        ) else {
            continue;
        };

        if !inner_bounds.contains(screen_pos) {
            continue;
        }

        let alpha = zoom_alpha * limb_alpha;
        if alpha < 0.08 {
            continue;
        }

        let (display_text, font, fill_col, halo_col, pad) =
            style_for_label(lbl, active_zoom, visual_mode, is_dark_surface, alpha);

        let is_volcano = lbl.category == LabelCategory::Volcano;
        let text_pos = if is_volcano {
            screen_pos + Vec2::new(0.0, 9.5)
        } else {
            screen_pos
        };

        let galley = painter.layout_no_wrap(display_text, font.clone(), fill_col);
        let text_size = galley.size();
        let rect = Rect::from_center_size(text_pos, text_size);
        let padded = rect.expand2(pad);

        // Priority-sorted 2D bounding-box collision culling.
        if placed_rects.iter().any(|r| r.intersects(padded)) {
            continue;
        }
        placed_rects.push(padded);

        if is_volcano {
            // Crisp cartographic summit triangle marker (`▲`) anchored on the volcanic peak.
            let a = (alpha * 245.0).round().clamp(0.0, 255.0) as u8;
            let tri_fill = Color32::from_rgba_unmultiplied(201, 59, 43, a);
            let tri_stroke = Color32::from_rgba_unmultiplied(24, 22, 22, a);
            let r = 4.2_f32;
            let pts = vec![
                Pos2::new(screen_pos.x, screen_pos.y - r * 1.15),
                Pos2::new(screen_pos.x - r, screen_pos.y + r * 0.75),
                Pos2::new(screen_pos.x + r, screen_pos.y + r * 0.75),
            ];
            painter.add(egui::Shape::convex_polygon(
                pts,
                tri_fill,
                egui::Stroke::new(1.1, tri_stroke),
            ));
        }

        // Crisp 4-way cartographic halo so text stays legible over dark mountains or oceans.
        let halo_offsets = [
            Vec2::new(-1.1, 0.0),
            Vec2::new(1.1, 0.0),
            Vec2::new(0.0, -1.1),
            Vec2::new(0.0, 1.1),
        ];
        for off in halo_offsets {
            painter.text(
                text_pos + off,
                Align2::CENTER_CENTER,
                galley.job.text.as_str(),
                font.clone(),
                halo_col,
            );
        }
        painter.text(
            text_pos,
            Align2::CENTER_CENTER,
            galley.job.text.as_str(),
            font,
            fill_col,
        );
    }
}

/// Projects a `MapLabel` using the exact same transform as `planet.wgsl` / `lines.wgsl`.
/// Returns `Some((screen_pos, limb_alpha))` when visible, or `None` when backface/antipodal-culled.
#[allow(clippy::too_many_arguments)]
fn project_label_to_screen(
    lbl: &MapLabel,
    viewport_rect: Rect,
    locked_flat: bool,
    flat_projection: FlatProjection,
    central_meridian_rad: f32,
    morph_t: f32,
    view_proj: glam::Mat4,
    eye: Vec3,
    m_center: Vec3,
    m_east: Vec3,
    m_north: Vec3,
    m_merc: glam::Vec2,
    m_scale: f32,
    flat_center: glam::Vec2,
    half_w: f32,
    half_h: f32,
) -> Option<(Pos2, f32)> {
    if locked_flat {
        let xy = flat_projection.forward_centered(lbl.lat_rad, lbl.lon_rad, central_meridian_rad);
        let ndc_x = (xy.x - flat_center.x) / half_w.max(1e-5);
        let ndc_y = (xy.y - flat_center.y) / half_h.max(1e-5);
        if ndc_x.abs() > 1.05 || ndc_y.abs() > 1.05 {
            return None;
        }
        let sx = viewport_rect.left() + (ndc_x * 0.5 + 0.5) * viewport_rect.width();
        let sy = viewport_rect.top() + (0.5 - ndc_y * 0.5) * viewport_rect.height();
        return Some((Pos2::new(sx, sy), 1.0));
    }

    // 3D Globe far-side backface culling with smooth limb fade.
    let view_dir = (eye - lbl.pos).normalize_or_zero();
    let ndotv = lbl.pos.dot(view_dir);
    let limb_alpha = if morph_t > 0.85 {
        1.0
    } else {
        if ndotv < 0.14 {
            return None;
        }
        ((ndotv - 0.14) / 0.24).clamp(0.0, 1.0)
    };

    let mut world_pos = lbl.pos;
    if morph_t > 0.0001 {
        let p_merc = FlatProjection::WebMercator.forward(lbl.lat_rad, lbl.lon_rad);
        let raw_dlon = p_merc.x - m_merc.x;
        let wrapped_dlon = raw_dlon - (2.0 * PI) * (raw_dlon / (2.0 * PI)).round();
        // Cull labels sitting on the far-side antipodal wrap seam during Auto morph.
        if wrapped_dlon.abs() > 2.65 {
            return None;
        }
        let dx = wrapped_dlon * m_scale;
        let dy = (p_merc.y - m_merc.y) * m_scale;
        let p_tangent = m_center + m_east * dx + m_north * dy;
        world_pos = lbl.pos.lerp(p_tangent, morph_t);
    }

    let clip: Vec4 = view_proj * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    if ndc_x.abs() > 1.05 || ndc_y.abs() > 1.05 {
        return None;
    }

    let sx = viewport_rect.left() + (ndc_x * 0.5 + 0.5) * viewport_rect.width();
    let sy = viewport_rect.top() + (0.5 - ndc_y * 0.5) * viewport_rect.height();
    Some((Pos2::new(sx, sy), limb_alpha))
}

fn style_for_label(
    lbl: &MapLabel,
    zoom: f32,
    visual_mode: VisualMode,
    is_dark_surface: bool,
    alpha: f32,
) -> (String, FontId, Color32, Color32, Vec2) {
    let a = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
    let halo_a = (alpha * 205.0).round().clamp(0.0, 255.0) as u8;

    let light_halo = match visual_mode {
        VisualMode::GoogleMaps => Color32::from_rgba_unmultiplied(245, 243, 239, halo_a),
        VisualMode::TopographicAtlas => Color32::from_rgba_unmultiplied(248, 246, 240, halo_a),
        VisualMode::Satellite => Color32::from_rgba_unmultiplied(12, 18, 28, halo_a),
        VisualMode::Scientific => {
            if is_dark_surface {
                Color32::from_rgba_unmultiplied(18, 22, 30, halo_a)
            } else {
                Color32::from_rgba_unmultiplied(248, 248, 245, halo_a)
            }
        }
    };

    match lbl.category {
        LabelCategory::Ocean => {
            // Classic wide-tracked cartographic ocean lettering.
            let tracked = wide_track(&lbl.text);
            let size = (11.5 + (zoom - 1.0).clamp(0.0, 2.5) * 0.8).clamp(11.0, 14.0);
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(188, 220, 245, (alpha * 225.0) as u8)
            } else if visual_mode == VisualMode::GoogleMaps {
                Color32::from_rgba_unmultiplied(64, 114, 142, (alpha * 225.0) as u8)
            } else {
                Color32::from_rgba_unmultiplied(28, 66, 104, (alpha * 225.0) as u8)
            };
            let halo = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(10, 24, 46, halo_a)
            } else {
                Color32::from_rgba_unmultiplied(220, 238, 246, (alpha * 165.0) as u8)
            };
            (
                tracked,
                FontId::new(size, FontFamily::Proportional),
                fill,
                halo,
                Vec2::new(14.0, 10.0),
            )
        }
        LabelCategory::Continent => {
            let size = (12.0 + (zoom - 1.0).clamp(0.0, 2.0) * 0.9).clamp(11.5, 14.5);
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(244, 246, 250, a)
            } else {
                Color32::from_rgba_unmultiplied(36, 40, 44, a)
            };
            (
                lbl.text.clone(),
                FontId::new(size, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(12.0, 8.0),
            )
        }
        LabelCategory::SeaOrLake => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(195, 228, 250, a)
            } else {
                Color32::from_rgba_unmultiplied(34, 84, 128, a)
            };
            (
                lbl.text.clone(),
                FontId::new(10.5, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(8.0, 5.0),
            )
        }
        LabelCategory::River => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(178, 218, 248, a)
            } else {
                Color32::from_rgba_unmultiplied(30, 88, 138, a)
            };
            (
                lbl.text.clone(),
                FontId::new(10.0, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(8.0, 5.0),
            )
        }
        LabelCategory::Volcano => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(255, 224, 210, a)
            } else {
                Color32::from_rgba_unmultiplied(132, 34, 24, a)
            };
            (
                lbl.text.clone(),
                FontId::new(10.0, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(8.0, 8.0),
            )
        }
        LabelCategory::MountainRange => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(238, 232, 222, a)
            } else {
                Color32::from_rgba_unmultiplied(88, 66, 48, a)
            };
            (
                wide_track(&lbl.text),
                FontId::new(9.8, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(10.0, 6.0),
            )
        }
        LabelCategory::DesertOrPlateau => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(245, 228, 185, a)
            } else {
                Color32::from_rgba_unmultiplied(134, 92, 42, a)
            };
            (
                lbl.text.clone(),
                FontId::new(10.0, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(10.0, 6.0),
            )
        }
        LabelCategory::BayOrStrait => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(182, 220, 246, a)
            } else {
                Color32::from_rgba_unmultiplied(38, 92, 134, a)
            };
            (
                lbl.text.clone(),
                FontId::new(9.6, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(7.0, 4.0),
            )
        }
        LabelCategory::IslandOrPeninsula => {
            let fill = if visual_mode == VisualMode::Satellite {
                Color32::from_rgba_unmultiplied(232, 236, 240, a)
            } else {
                Color32::from_rgba_unmultiplied(54, 58, 62, a)
            };
            (
                lbl.text.clone(),
                FontId::new(9.6, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(7.0, 4.0),
            )
        }
        LabelCategory::Country | LabelCategory::City => {
            let fill = if is_dark_surface {
                Color32::from_rgba_unmultiplied(240, 244, 248, a)
            } else {
                Color32::from_rgba_unmultiplied(24, 26, 28, a)
            };
            (
                lbl.text.clone(),
                FontId::new(11.5, FontFamily::Proportional),
                fill,
                light_halo,
                Vec2::new(8.0, 6.0),
            )
        }
    }
}

/// Inserts subtle letter-spacing into uppercase ocean names (e.g. `"VALENOR"` -> `"V A L E N O R"`).
fn wide_track(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push(ch);
    }
    out
}
