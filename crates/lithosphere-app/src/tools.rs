//! 3D & 2D raycast picking for cursor lat/lon telemetry across 3D Globe,
//! zoom-driven `Auto` morph, and all 4 locked `Flat` 2D projections.

use crate::app::ViewMode;
use crate::camera::GlobeCamera;
use eframe::egui;
use glam::{Vec2, Vec3, Vec4};
use lithosphere_core::{
    CrustType, FlatProjection, KoppenBiome, LakeKind, Lithology, World, lat_lon_to_vec3,
    vec3_to_lat_lon_deg,
};

/// Result of picking the cursor against either the 3D globe or a 2D flat projection.
#[derive(Debug, Clone, Copy)]
pub struct CursorTelemetry {
    /// Unit-sphere surface point under the cursor.
    pub surface_pos: Vec3,
    /// 2D map coordinates `(x, y)` in radian scale when picking in flat mode (or Mercator in Auto).
    pub flat_xy: Vec2,
    /// Latitude in degrees (`-90.0 ..= +90.0`).
    pub lat_deg: f32,
    /// Longitude in degrees (`-180.0 ..= +180.0`).
    pub lon_deg: f32,
    /// Nearest icosphere vertex index (used by downstream polity/region inspection).
    #[allow(dead_code)]
    pub vertex_id: u32,
    /// Sampled elevation in meters at the nearest vertex.
    pub elevation_m: f32,
    /// Sampled mean annual temperature in Celsius at the nearest vertex.
    pub temperature_c: f32,
    /// Annual precipitation in mm/yr.
    pub rainfall_mm: f32,
    /// Simplified Köppen-Geiger climate biome.
    pub biome: KoppenBiome,
    /// True if this cell is an inland lake or landlocked inland sea.
    pub is_lake: bool,
    /// Water depth in meters if `is_lake` is true.
    pub lake_depth_m: f32,
    /// Physical lake/evaporite classification (`None`, `Freshwater`, `Saline`, `Playa`).
    pub lake_kind: LakeKind,
    /// Depositional wetland/delta intensity (`0..1`).
    pub wetland_factor: f32,
    /// Warm shallow coral reef intensity (`0..1`).
    pub reef_factor: f32,
    /// Broad surface geology / lithology.
    pub lithology: Lithology,
    /// Tectonic plate ID owning this cell.
    pub plate_id: u16,
    /// Oceanic or continental crust at this cell.
    pub crust_type: CrustType,
    /// Lithospheric crust age in Myr.
    pub crust_age_myr: f32,
}

/// Picks the surface point under `pointer_pos` (logical egui coordinates) inside `viewport_rect`
/// for the active `view_mode` and `flat_projection`.
pub fn raycast_viewport(
    camera: &GlobeCamera,
    view_mode: ViewMode,
    flat_projection: FlatProjection,
    central_meridian_rad: f32,
    viewport_rect: egui::Rect,
    pointer_pos: egui::Pos2,
    world: &World,
) -> Option<CursorTelemetry> {
    if !viewport_rect.contains(pointer_pos)
        || viewport_rect.width() <= 1.0
        || viewport_rect.height() <= 1.0
    {
        return None;
    }

    let u = (pointer_pos.x - viewport_rect.left()) / viewport_rect.width();
    let v = (pointer_pos.y - viewport_rect.top()) / viewport_rect.height();
    let aspect = viewport_rect.width() / viewport_rect.height();

    let (hit_pos, flat_xy) = pick_surface_uv(
        camera,
        view_mode,
        flat_projection,
        central_meridian_rad,
        aspect,
        u,
        v,
    )?;
    let (lat_deg, lon_deg) = vec3_to_lat_lon_deg(hit_pos);
    let vertex_id = world.physical.nearest_vertex(hit_pos);
    let idx = vertex_id as usize;

    let biome_id = world.physical.biome.get(idx).copied().unwrap_or(0);
    Some(CursorTelemetry {
        surface_pos: hit_pos,
        flat_xy,
        lat_deg,
        lon_deg,
        vertex_id,
        elevation_m: world.physical.elevation.get(idx).copied().unwrap_or(0.0),
        temperature_c: world.physical.temperature.get(idx).copied().unwrap_or(0.0),
        rainfall_mm: world.physical.rainfall.get(idx).copied().unwrap_or(0.0),
        biome: KoppenBiome::from_id(biome_id),
        is_lake: world.hydrology.is_lake.get(idx).copied().unwrap_or(false),
        lake_depth_m: world.hydrology.lake_depth_m.get(idx).copied().unwrap_or(0.0),
        lake_kind: world.hydrology.lake_kind.get(idx).copied().unwrap_or_default(),
        wetland_factor: world.hydrology.wetland_factor.get(idx).copied().unwrap_or(0.0),
        reef_factor: world.hydrology.reef_factor.get(idx).copied().unwrap_or(0.0),
        lithology: world.hydrology.lithology.get(idx).copied().unwrap_or_default(),
        plate_id: world.physical.plate_id.get(idx).copied().unwrap_or(0),
        crust_type: world
            .physical
            .crust_type
            .get(idx)
            .copied()
            .unwrap_or(CrustType::Oceanic),
        crust_age_myr: world.physical.crust_age.get(idx).copied().unwrap_or(0.0),
    })
}

/// Core viewport picker returning `(unit_sphere_pos, flat_map_xy)` for normalized screen UVs `u, v in [0, 1]`.
pub fn pick_surface_uv(
    camera: &GlobeCamera,
    view_mode: ViewMode,
    flat_projection: FlatProjection,
    central_meridian_rad: f32,
    aspect: f32,
    u: f32,
    v: f32,
) -> Option<(Vec3, Vec2)> {
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;

    // 1. Locked 2D Flat orthographic mode: exact inverse of the selected flat projection.
    if view_mode == ViewMode::Flat {
        let extents = camera.flat_half_extents(aspect, flat_projection);
        let xy = Vec2::new(
            camera.flat_center.x + ndc_x * extents.x,
            camera.flat_center.y + ndc_y * extents.y,
        );
        let (lat_rad, lon_rad) = flat_projection.inverse_centered(xy, central_meridian_rad)?;
        return Some((lat_lon_to_vec3(lat_rad, lon_rad), xy));
    }

    let morph_t = camera.morph_t(view_mode);
    let (ray_origin, ray_dir) = perspective_ray_ndc(camera, aspect, ndc_x, ndc_y)?;

    // 2. Pure 3D Globe mode (or Auto below zoom 3.0): exact ray-unit-sphere intersection.
    if morph_t <= 0.001 {
        let hit = intersect_unit_sphere(ray_origin, ray_dir)?;
        let (lat, lon) = lithosphere_core::vec3_to_lat_lon(hit);
        let xy = FlatProjection::WebMercator.forward(lat, lon);
        return Some((hit, xy));
    }

    // 3. Fully morphed Auto Web Mercator (`zoom >= 5.0`): exact ray-tangent-plane intersection.
    if morph_t >= 0.999 {
        return intersect_morph_tangent_plane(camera, ray_origin, ray_dir);
    }

    // 4. Mid-morph (`0.001 < morph_t < 0.999`): blend sphere & tangent-plane hits smoothly.
    let sphere_hit = intersect_unit_sphere(ray_origin, ray_dir);
    let plane_hit = intersect_morph_tangent_plane(camera, ray_origin, ray_dir);

    match (sphere_hit, plane_hit) {
        (Some(sp), Some((pp, _))) => {
            let blended = sp.lerp(pp, morph_t).normalize();
            let (lat, lon) = lithosphere_core::vec3_to_lat_lon(blended);
            let xy = FlatProjection::WebMercator.forward(lat, lon);
            Some((blended, xy))
        }
        (None, Some(p)) => Some(p),
        (Some(sp), None) => {
            let (lat, lon) = lithosphere_core::vec3_to_lat_lon(sp);
            Some((sp, FlatProjection::WebMercator.forward(lat, lon)))
        }
        (None, None) => None,
    }
}

fn perspective_ray_ndc(
    camera: &GlobeCamera,
    aspect: f32,
    ndc_x: f32,
    ndc_y: f32,
) -> Option<(Vec3, Vec3)> {
    let inv_view_proj = camera.view_proj_matrix(aspect).inverse();
    let near_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let far_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    if near_h.w.abs() < 1e-6 || far_h.w.abs() < 1e-6 {
        return None;
    }

    let near = near_h.truncate() / near_h.w;
    let far = far_h.truncate() / far_h.w;
    let ray_origin = camera.eye_pos();
    let ray_dir = (far - near).normalize_or_zero();
    if ray_dir.length_squared() == 0.0 {
        return None;
    }
    Some((ray_origin, ray_dir))
}

fn intersect_unit_sphere(ray_origin: Vec3, ray_dir: Vec3) -> Option<Vec3> {
    let b = ray_origin.dot(ray_dir);
    let c = ray_origin.dot(ray_origin) - 1.0;
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return None;
    }
    let t = -b - discriminant.sqrt();
    if t <= 0.0 {
        return None;
    }
    Some((ray_origin + ray_dir * t).normalize())
}

fn intersect_morph_tangent_plane(
    camera: &GlobeCamera,
    ray_origin: Vec3,
    ray_dir: Vec3,
) -> Option<(Vec3, Vec2)> {
    let frame = camera.morph_tangent_frame();
    let denom = ray_dir.dot(frame.center_dir);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (frame.center_dir - ray_origin).dot(frame.center_dir) / denom;
    if t <= 0.0 {
        return None;
    }
    let hit = ray_origin + ray_dir * t;
    let rel = hit - frame.center_dir;
    let dx = rel.dot(frame.east) / frame.merc_scale;
    let dy = rel.dot(frame.north) / frame.merc_scale;
    // Wrap Mercator X cleanly into [-PI, +PI] so picking works continuously across ±180° in Auto mode.
    let mut mx = frame.merc_center.x + dx;
    let two_pi = 2.0 * std::f32::consts::PI;
    mx -= two_pi * (mx / two_pi).round();
    let merc_xy = Vec2::new(mx, frame.merc_center.y + dy);
    let (lat_rad, lon_rad) = FlatProjection::WebMercator.inverse(merc_xy)?;
    Some((lat_lon_to_vec3(lat_rad, lon_rad), merc_xy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_raycast_matches_camera_center_lat_lon_across_globe_and_auto_morph() {
        for zoom in [1.35_f32, 3.0, 4.0, 5.0, 6.5] {
            let mut cam = GlobeCamera::default();
            cam.center_lat = 23.5_f32.to_radians();
            cam.center_lon = -45.0_f32.to_radians();
            cam.zoom = zoom;

            let (hit, _) = pick_surface_uv(
                &cam,
                ViewMode::Auto,
                FlatProjection::WebMercator,
                0.0,
                16.0 / 9.0,
                0.5,
                0.5,
            )
            .unwrap_or_else(|| panic!("Center of viewport must hit at zoom {zoom}"));
            let (lat_deg, lon_deg) = vec3_to_lat_lon_deg(hit);

            assert!((lat_deg - 23.5).abs() < 1e-2, "zoom {zoom}: got lat {lat_deg}");
            assert!((lon_deg - (-45.0)).abs() < 1e-2, "zoom {zoom}: got lon {lon_deg}");
        }
    }

    #[test]
    fn flat_mode_picking_works_for_all_four_projections() {
        for proj in FlatProjection::ALL {
            let mut cam = GlobeCamera::default();
            cam.zoom = 1.0;
            cam.flat_center = Vec2::ZERO;

            // Center of flat viewport is always (0°N, 0°E) when central_meridian = 0.
            let (hit, _) = pick_surface_uv(&cam, ViewMode::Flat, proj, 0.0, 16.0 / 9.0, 0.5, 0.5)
                .unwrap_or_else(|| panic!("Center of {proj:?} map must hit"));
            let (lat_deg, lon_deg) = vec3_to_lat_lon_deg(hit);
            assert!(lat_deg.abs() < 1e-3, "{proj:?} center lat={lat_deg}");
            assert!(lon_deg.abs() < 1e-3, "{proj:?} center lon={lon_deg}");

            // Center of flat viewport shifts to central_meridian when set.
            let cm = 142.0_f32.to_radians();
            let (hit_cm, _) = pick_surface_uv(&cam, ViewMode::Flat, proj, cm, 16.0 / 9.0, 0.5, 0.5)
                .unwrap_or_else(|| panic!("Shifted center of {proj:?} map must hit"));
            let (lat_cm, lon_cm) = vec3_to_lat_lon_deg(hit_cm);
            assert!(lat_cm.abs() < 1e-3, "{proj:?} shifted center lat={lat_cm}");
            assert!((lon_cm - 142.0).abs() < 1e-2, "{proj:?} shifted center lon={lon_cm}");

            // Far outer corner outside map bounds must return None.
            let corner = pick_surface_uv(&cam, ViewMode::Flat, proj, 0.0, 16.0 / 9.0, 0.005, 0.005);
            assert!(corner.is_none(), "{proj:?} far outer corner should be off-map");
        }
    }

    #[test]
    fn corner_raycast_misses_globe_when_zoomed_out() {
        let mut cam = GlobeCamera::default();
        cam.zoom = 0.8;
        let hit = pick_surface_uv(
            &cam,
            ViewMode::Globe,
            FlatProjection::WebMercator,
            0.0,
            16.0 / 9.0,
            0.01,
            0.01,
        );
        assert!(hit.is_none(), "Far viewport corner should miss the globe");
    }
}
