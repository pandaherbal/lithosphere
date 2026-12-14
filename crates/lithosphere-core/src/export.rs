//! Parallel map, 16-bit heightmap, and Web Mercator (EPSG:3857) XYZ slippy tile exporter
//! with barycentric spherical triangle sampling and `tiny-skia` vector river rasterization
//! (ARCHITECTURE.md §7, Phase 5).

use crate::hydrology::river_segment_crosses_seam;
use crate::projection::{FlatProjection, wrap_longitude};
use crate::sphere::{NO_NEIGHBOR, lat_lon_to_vec3};
use crate::tectonics::{MAX_ELEVATION_M, MIN_ELEVATION_M};
use crate::world::World;
use glam::{Vec2, Vec3};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::fmt;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use tiny_skia::{IntSize, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform};

/// Visual rendering mode mirrored on CPU for pixel-accurate exports matching `planet.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportVisualStyle {
    GoogleMaps,
    TopographicAtlas,
    Satellite,
    /// Scientific data overlay (`0=Plates, 1=Elevation, 2=Rainfall, 3=Temp, 4=Köppen, 5=Winds, 6=Currents`).
    Scientific(u8),
    /// Plain pure-white canvas (`#FFFFFF`) with crisp watertight `#000000` black outlines
    /// along every water/land boundary (oceans, inner seas, islands & lakes) for Photoshop/GIMP.
    /// When `fill_water_blue` is true, water bodies fill with flat cartographic light blue (`#C6E4F6`).
    BlankOutline { fill_water_blue: bool },
}

/// Configuration for exporting a full-world 2D projected PNG map.
#[derive(Debug, Clone, Copy)]
pub struct ProjectionExportConfig {
    pub projection: FlatProjection,
    pub style: ExportVisualStyle,
    pub width: u32,
    pub height: u32,
    pub include_rivers: bool,
    pub show_plate_boundaries: bool,
    pub dark_background: bool,
    /// Central meridian in radians (`0.0` = Prime Meridian, cut at `±180°`).
    pub central_meridian_rad: f32,
}

impl Default for ProjectionExportConfig {
    fn default() -> Self {
        Self {
            projection: FlatProjection::Equirectangular,
            style: ExportVisualStyle::GoogleMaps,
            width: 2048,
            height: 1024,
            include_rivers: true,
            show_plate_boundaries: false,
            dark_background: false,
            central_meridian_rad: 0.0,
        }
    }
}

/// Configuration for exporting a Web Mercator (EPSG:3857) XYZ slippy map tile pyramid
/// (`tiles/{z}/{x}/{y}.png`, compatible with Leaflet, MapLibre, and QGIS).
#[derive(Debug, Clone, Copy)]
pub struct XyzTileExportConfig {
    pub style: ExportVisualStyle,
    pub min_zoom: u8,
    pub max_zoom: u8,
    /// Tile edge size in pixels (`256` or `512`).
    pub tile_size: u32,
    pub include_rivers: bool,
    pub show_plate_boundaries: bool,
    /// Central meridian in radians (`0.0` = Prime Meridian, cut at `±180°`).
    pub central_meridian_rad: f32,
}

impl Default for XyzTileExportConfig {
    fn default() -> Self {
        Self {
            style: ExportVisualStyle::GoogleMaps,
            min_zoom: 0,
            max_zoom: 3,
            tile_size: 256,
            include_rivers: true,
            show_plate_boundaries: false,
            central_meridian_rad: 0.0,
        }
    }
}

/// Errors produced during PNG, heightmap, or XYZ tile export.
#[derive(Debug)]
pub enum ExportError {
    Io(std::io::Error),
    Png(String),
    InvalidDimensions(u32, u32),
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "Export I/O error: {e}"),
            Self::Png(e) => write!(f, "PNG encoding error: {e}"),
            Self::InvalidDimensions(w, h) => write!(f, "Invalid export dimensions: {w}x{h}"),
        }
    }
}

impl std::error::Error for ExportError {}

impl From<std::io::Error> for ExportError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Smooth barycentric surface sample at an arbitrary unit-sphere direction.
#[derive(Clone, Copy)]
struct SurfaceSample {
    elev: f32,
    slope_e: f32,
    slope_n: f32,
    rain_mm: f32,
    temp_c: f32,
    biome_id: u8,
    current_c: f32,
    lake_depth: f32,
    plate_color: f32,
    plate_boundary: f32,
    wind_zonal: f32,
    wind_meridional: f32,
}

/// Precomputed acceleration structure for fast barycentric spherical sampling across `World`.
pub struct SphereTriSampler<'a> {
    world: &'a World,
    vertex_tris: Vec<Vec<u32>>,
    slope_en: Vec<[f32; 2]>,
    plate_color: Vec<f32>,
    plate_boundary: Vec<f32>,
    gpu_lake_depth: Vec<f32>,
    wind_en: Vec<[f32; 2]>,
    sea_level: f32,
    seed_off: Vec3,
}

impl<'a> SphereTriSampler<'a> {
    pub fn new(world: &'a World) -> Self {
        let p = &world.physical;
        let n = p.positions.len();
        let sea_level = world.hydrology_config.sea_level_offset_m;

        let mut vertex_tris: Vec<Vec<u32>> = vec![Vec::with_capacity(6); n];
        for (ti, &[a, b, c]) in p.triangles.iter().enumerate() {
            let t = ti as u32;
            vertex_tris[a as usize].push(t);
            vertex_tris[b as usize].push(t);
            vertex_tris[c as usize].push(t);
        }

        let plate_lookup = world.tectonics.plate_color_lookup();
        let derived: Vec<([f32; 2], f32, f32, [f32; 2])> = (0..n)
            .into_par_iter()
            .map(|i| {
                let pos = p.positions[i];
                let z0 = p.elevation[i];
                let pid0 = p.plate_id[i];
                let east = Vec3::Y.cross(pos).normalize_or(Vec3::X);
                let north = pos.cross(east).normalize_or(Vec3::Y);

                let mut ge = 0.0_f32;
                let mut we = 0.0_f32;
                let mut gn = 0.0_f32;
                let mut wn = 0.0_f32;
                let mut is_bound = 0.0_f32;
                for &nbr in &p.neighbors[i] {
                    if nbr == NO_NEIGHBOR {
                        continue;
                    }
                    let ni = nbr as usize;
                    if p.plate_id[ni] != pid0 {
                        is_bound = 1.0;
                    }
                    let dp = p.positions[ni] - pos;
                    let de = dp.dot(east);
                    let dn = dp.dot(north);
                    let dz = p.elevation[ni] - z0;
                    ge += dz * de;
                    we += de * de;
                    gn += dz * dn;
                    wn += dn * dn;
                }
                let se = if we > 1e-8 { ge / we } else { 0.0 };
                let sn = if wn > 1e-8 { gn / wn } else { 0.0 };
                let pcol = plate_lookup
                    .get(&pid0)
                    .copied()
                    .unwrap_or_else(|| ((pid0 as f32) * 0.618_034).fract());
                let w = p.wind.get(i).copied().unwrap_or(Vec3::ZERO);
                ([se, sn], pcol, is_bound, [w.dot(east), w.dot(north)])
            })
            .collect();

        let mut slope_en = Vec::with_capacity(n);
        let mut plate_color = Vec::with_capacity(n);
        let mut plate_boundary = Vec::with_capacity(n);
        let mut wind_en = Vec::with_capacity(n);
        for (s, pc, pb, w) in derived {
            slope_en.push(s);
            plate_color.push(pc);
            plate_boundary.push(pb);
            wind_en.push(w);
        }

        let gpu_lake_depth: Vec<f32> = (0..n)
            .map(|i| {
                if p.elevation[i] > sea_level {
                    world.hydrology.lake_shore_sdf.get(i).copied().unwrap_or(-500.0)
                } else {
                    -500.0
                }
            })
            .collect();

        let h = world.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let seed_off = Vec3::new(
            (h & 0xFFFF) as f32 * 0.001,
            ((h >> 16) & 0xFFFF) as f32 * 0.001,
            ((h >> 32) & 0xFFFF) as f32 * 0.001,
        );

        Self {
            world,
            vertex_tris,
            slope_en,
            plate_color,
            plate_boundary,
            gpu_lake_depth,
            wind_en,
            sea_level,
            seed_off,
        }
    }

    /// Walks greedily from `hint` to the nearest icosphere vertex to `dir` (typically 0–2 hops
    /// along adjacent scanline pixels!).
    #[inline]
    fn nearest_from_hint(&self, dir: Vec3, hint: &mut u32) -> usize {
        let positions = &self.world.physical.positions;
        let neighbors = &self.world.physical.neighbors;
        let mut best = (*hint as usize).min(positions.len().saturating_sub(1));
        let mut best_dot = positions[best].dot(dir);

        // If `hint` is on the opposite hemisphere, reset quickly across icosahedron corners (0..12).
        if best_dot < 0.0 {
            for i in 0..12.min(positions.len()) {
                let d = positions[i].dot(dir);
                if d > best_dot {
                    best_dot = d;
                    best = i;
                }
            }
        }

        loop {
            let mut improved = false;
            for &nbr in &neighbors[best] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let ni = nbr as usize;
                let d = positions[ni].dot(dir);
                if d > best_dot + 1e-7 {
                    best_dot = d;
                    best = ni;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        *hint = best as u32;
        best
    }

    /// Finds the containing icosphere triangle & barycentric weights `(v0, v1, v2, w0, w1, w2)`.
    #[inline]
    fn barycentric_at(&self, dir: Vec3, hint: &mut u32) -> (usize, usize, usize, f32, f32, f32) {
        let best = self.nearest_from_hint(dir, hint);
        let positions = &self.world.physical.positions;
        let triangles = &self.world.physical.triangles;

        for &ti in &self.vertex_tris[best] {
            let [a, b, c] = triangles[ti as usize];
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let pa = positions[ia];
            let pb = positions[ib];
            let pc = positions[ic];

            // Spherical triple-product barycentric coordinates (triangles are outward-CCW).
            let w0 = dir.dot(pb.cross(pc));
            let w1 = dir.dot(pc.cross(pa));
            let w2 = dir.dot(pa.cross(pb));
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                let sum = (w0 + w1 + w2).max(1e-8);
                return (ia, ib, ic, w0.max(0.0) / sum, w1.max(0.0) / sum, w2.max(0.0) / sum);
            }
        }

        (best, best, best, 1.0, 0.0, 0.0)
    }

    #[inline]
    fn sample_elevation(&self, dir: Vec3, hint: &mut u32) -> f32 {
        let (ia, ib, ic, w0, w1, w2) = self.barycentric_at(dir, hint);
        let e = &self.world.physical.elevation;
        e[ia] * w0 + e[ib] * w1 + e[ic] * w2
    }

    #[inline]
    fn sample(&self, dir: Vec3, hint: &mut u32) -> SurfaceSample {
        let (ia, ib, ic, w0, w1, w2) = self.barycentric_at(dir, hint);
        let p = &self.world.physical;
        let dom = if w0 >= w1 && w0 >= w2 {
            ia
        } else if w1 >= w2 {
            ib
        } else {
            ic
        };

        let cur = &self.world.climate_diag.current_anomaly_c;
        let raw_elev =
            (p.elevation[ia] * w0 + p.elevation[ib] * w1 + p.elevation[ic] * w2) - self.sea_level;
        let slope_e = self.slope_en[ia][0] * w0 + self.slope_en[ib][0] * w1 + self.slope_en[ic][0] * w2;
        let slope_n = self.slope_en[ia][1] * w0 + self.slope_en[ib][1] * w1 + self.slope_en[ic][1] * w2;
        let rain_mm = p.rainfall[ia] * w0 + p.rainfall[ib] * w1 + p.rainfall[ic] * w2;
        let temp_c = p.temperature[ia] * w0 + p.temperature[ib] * w1 + p.temperature[ic] * w2;
        let base_lake_sdf = self.gpu_lake_depth[ia] * w0
            + self.gpu_lake_depth[ib] * w1
            + self.gpu_lake_depth[ic] * w2;

        let abs_lat = dir.y.clamp(-1.0, 1.0).asin().abs().to_degrees();
        let slope_norm = (slope_e * slope_e + slope_n * slope_n).sqrt() / 42_000.0;
        let elev = raw_elev
            + universal_coast_delta_m(dir, raw_elev, slope_norm, self.seed_off)
            + glacial_fjord_delta_m(dir, abs_lat, raw_elev, slope_norm, self.seed_off);
        let mesh_lake_sdf =
            base_lake_sdf + highland_lake_fractal_delta_m(dir, base_lake_sdf, self.seed_off);
        let lake_depth = mesh_lake_sdf.max(glacial_lakeland_sdf_m(
            dir,
            abs_lat,
            elev,
            rain_mm,
            temp_c,
            slope_norm,
            self.seed_off,
        ));

        SurfaceSample {
            elev,
            slope_e,
            slope_n,
            rain_mm,
            temp_c,
            biome_id: p.biome.get(dom).copied().unwrap_or(0),
            current_c: cur.get(ia).copied().unwrap_or(0.0) * w0
                + cur.get(ib).copied().unwrap_or(0.0) * w1
                + cur.get(ic).copied().unwrap_or(0.0) * w2,
            lake_depth,
            plate_color: self.plate_color[dom],
            plate_boundary: self.plate_boundary[ia] * w0
                + self.plate_boundary[ib] * w1
                + self.plate_boundary[ic] * w2,
            wind_zonal: self.wind_en[ia][0] * w0
                + self.wind_en[ib][0] * w1
                + self.wind_en[ic][0] * w2,
            wind_meridional: self.wind_en[ia][1] * w0
                + self.wind_en[ib][1] * w1
                + self.wind_en[ic][1] * w2,
        }
    }
}

/// Exports a full-world 2D map projection as a crisp RGBA PNG (with optional `tiny-skia` vector rivers).
pub fn export_projection_png(
    world: &World,
    path: &Path,
    cfg: &ProjectionExportConfig,
) -> Result<(), ExportError> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err(ExportError::InvalidDimensions(cfg.width, cfg.height));
    }
    let sampler = SphereTriSampler::new(world);
    let (max_x, max_y) = (PI, cfg.projection.max_y());
    let w = cfg.width as usize;
    let h = cfg.height as usize;

    // Sample the projection grid in parallel so we have exact 1-pixel screen-space derivatives
    // (`fwidth(elev)` and `fwidth(lake_depth)`) matching `planet.wgsl` coastlines!
    let sampler_ref = &sampler;
    let samples: Vec<Option<(SurfaceSample, f32, f32)>> = (0..h)
        .into_par_iter()
        .flat_map_iter(|py| {
            let mut hint = 0u32;
            let ny = 1.0 - 2.0 * ((py as f32 + 0.5) / h as f32);
            let map_y = ny * max_y;
            (0..w).map(move |px| {
                let nx = 2.0 * ((px as f32 + 0.5) / w as f32) - 1.0;
                let map_x = nx * max_x;
                let (lat, lon) = cfg
                    .projection
                    .inverse_centered(Vec2::new(map_x, map_y), cfg.central_meridian_rad)?;
                let dir = lat_lon_to_vec3(lat, lon);
                Some((sampler_ref.sample(dir, &mut hint), lat, lon))
            })
        })
        .collect();

    let is_blank_outline = matches!(cfg.style, ExportVisualStyle::BlankOutline { .. });
    let bg_rgba: [u8; 4] = if is_blank_outline {
        [255, 255, 255, 255]
    } else if cfg.dark_background {
        [18, 22, 30, 255]
    } else {
        [246, 244, 238, 255]
    };

    let mut rgba = vec![0u8; w * h * 4];
    if let ExportVisualStyle::BlankOutline { fill_water_blue } = cfg.style {
        // Compute exact binary water/land mask (sea-level & lake aware) so every coastline,
        // island, inner sea, and lake gets a 100% watertight `#000000` outline on `#FFFFFF`
        // (with optional flat cartographic light-blue `#C6E4F6` water fill).
        let is_land_px: Vec<u8> = samples
            .par_iter()
            .map(|opt| match opt {
                Some((s, _, _)) => {
                    if s.elev > 0.0 && s.lake_depth <= 0.0 {
                        2 // dry land
                    } else {
                        1 // water (ocean, inner sea, or lake)
                    }
                }
                None => 0, // outside projection silhouette
            })
            .collect();

        let water_rgba: [u8; 4] = if fill_water_blue {
            [198, 228, 246, 255] // Flat light blue (#C6E4F6) for easy Magic Wand / Paint Bucket
        } else {
            [255, 255, 255, 255]
        };

        let thick_2px = cfg.width >= 6144;
        rgba.par_chunks_mut(w * 4).enumerate().for_each(|(py, row)| {
            for px in 0..w {
                let idx = py * w + px;
                let out = &mut row[px * 4..px * 4 + 4];
                let me = is_land_px[idx];
                if me == 0 {
                    out.copy_from_slice(&bg_rgba);
                    continue;
                }

                // A land pixel bordering any 4-connected water pixel forms a watertight 1px outline;
                // at 8K (`>= 6144px`), also stroke the adjacent water pixel for a crisp 2px line.
                let mut is_edge = false;
                let check_target = if me == 2 { 1u8 } else if thick_2px { 2u8 } else { 255u8 };
                if check_target != 255 {
                    let left = if px > 0 { is_land_px[idx - 1] } else { me };
                    let right = if px + 1 < w { is_land_px[idx + 1] } else { me };
                    let up = if py > 0 { is_land_px[idx - w] } else { me };
                    let down = if py + 1 < h { is_land_px[idx + w] } else { me };
                    if left == check_target
                        || right == check_target
                        || up == check_target
                        || down == check_target
                    {
                        is_edge = true;
                    }
                }

                if is_edge {
                    out.copy_from_slice(&[0, 0, 0, 255]);
                } else if me == 1 {
                    out.copy_from_slice(&water_rgba);
                } else {
                    out.copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        });
    } else {
        rgba.par_chunks_mut(w * 4).enumerate().for_each(|(py, row)| {
            for px in 0..w {
                let idx = py * w + px;
                let out = &mut row[px * 4..px * 4 + 4];
                let Some((s, lat, lon)) = samples[idx] else {
                    out.copy_from_slice(&bg_rgba);
                    continue;
                };

                let (elev_fw, lake_fw) = sample_fwidth(&samples, w, h, px, py, s.elev, s.lake_depth);
                let rgb = shade_surface_sample(
                    s,
                    lat,
                    lon,
                    elev_fw,
                    lake_fw,
                    cfg.style,
                    cfg.show_plate_boundaries,
                );
                out[0] = rgb[0];
                out[1] = rgb[1];
                out[2] = rgb[2];
                out[3] = 255;
            }
        });
    }

    // Rasterize crisp anti-aliased vector rivers via `tiny-skia` on top of the terrain.
    let size = IntSize::from_wh(cfg.width, cfg.height)
        .ok_or(ExportError::InvalidDimensions(cfg.width, cfg.height))?;
    let mut pixmap = Pixmap::from_vec(rgba, size)
        .ok_or(ExportError::InvalidDimensions(cfg.width, cfg.height))?;

    if cfg.include_rivers && !world.hydrology.rivers.is_empty() {
        let px_scale = (cfg.width as f32 / 1400.0).clamp(0.75, 3.0);
        rasterize_rivers_on_pixmap(
            &mut pixmap,
            world,
            cfg.style,
            px_scale,
            1_400.0,
            cfg.central_meridian_rad,
            |lat, lon| {
                let xy = cfg
                    .projection
                    .forward_centered(lat, lon, cfg.central_meridian_rad);
                let sx = (xy.x / max_x * 0.5 + 0.5) * cfg.width as f32;
                let sy = (0.5 - xy.y / max_y * 0.5) * cfg.height as f32;
                (sx, sy)
            },
        );
    }

    write_rgba_png(path, cfg.width, cfg.height, pixmap.data())
}

/// Exports a lossless 16-bit grayscale equirectangular heightmap PNG (`-11,000 m .. +9,000 m` -> `0..=65535`).
pub fn export_heightmap_16bit_png(
    world: &World,
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(), ExportError> {
    export_heightmap_16bit_png_with_meridian(world, path, width, height, 0.0)
}

/// Exports a lossless 16-bit grayscale equirectangular heightmap PNG centered on `central_meridian_rad`.
pub fn export_heightmap_16bit_png_with_meridian(
    world: &World,
    path: &Path,
    width: u32,
    height: u32,
    central_meridian_rad: f32,
) -> Result<(), ExportError> {
    if width == 0 || height == 0 {
        return Err(ExportError::InvalidDimensions(width, height));
    }
    let sampler = SphereTriSampler::new(world);
    let w = width as usize;
    let h = height as usize;
    let span = (MAX_ELEVATION_M - MIN_ELEVATION_M).max(1.0);

    // 16-bit big-endian grayscale byte buffer (2 bytes per pixel per PNG specification).
    let mut bytes = vec![0u8; w * h * 2];
    bytes
        .par_chunks_mut(w * 2)
        .enumerate()
        .for_each(|(py, row)| {
            let mut hint = 0u32;
            let lat = (0.5 - (py as f32 + 0.5) / h as f32) * PI;
            for px in 0..w {
                let lon = wrap_longitude(
                    ((px as f32 + 0.5) / w as f32 - 0.5) * (2.0 * PI) + central_meridian_rad,
                );
                let dir = lat_lon_to_vec3(lat, lon);
                let elev = sampler.sample_elevation(dir, &mut hint);
                let norm = ((elev - MIN_ELEVATION_M) / span).clamp(0.0, 1.0);
                let v16 = (norm * 65535.0).round() as u16;
                let be = v16.to_be_bytes();
                row[px * 2] = be[0];
                row[px * 2 + 1] = be[1];
            }
        });

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| ExportError::Png(e.to_string()))?;
    png_writer
        .write_image_data(&bytes)
        .map_err(|e| ExportError::Png(e.to_string()))?;
    Ok(())
}

/// Counts total tiles in an EPSG:3857 zoom range `min_zoom..=max_zoom`.
pub fn count_xyz_tiles(min_zoom: u8, max_zoom: u8) -> usize {
    let lo = min_zoom.min(max_zoom);
    let hi = max_zoom.max(min_zoom);
    let mut total = 0usize;
    for z in lo..=hi {
        let side = 1usize << (z as usize);
        total += side * side;
    }
    total
}

/// Exports Web Mercator (`EPSG:3857`) XYZ slippy map tiles `{output_dir}/{z}/{x}/{y}.png`
/// in parallel via `rayon`, reporting live `(completed_tiles, total_tiles)` progress.
pub fn export_xyz_tiles<F>(
    world: &World,
    output_dir: &Path,
    cfg: &XyzTileExportConfig,
    on_progress: F,
) -> Result<usize, ExportError>
where
    F: Fn(usize, usize) + Send + Sync,
{
    let tile_size = cfg.tile_size.clamp(64, 1024);
    let lo = cfg.min_zoom.min(cfg.max_zoom);
    let hi = cfg.max_zoom.max(cfg.min_zoom);
    let total = count_xyz_tiles(lo, hi);

    // Pre-create all `{output_dir}/{z}/{x}` directories sequentially so parallel workers never race.
    let mut tile_coords: Vec<(u8, u32, u32)> = Vec::with_capacity(total);
    for z in lo..=hi {
        let n = 1u32 << (z as u32);
        for x in 0..n {
            fs::create_dir_all(output_dir.join(z.to_string()).join(x.to_string()))?;
            for y in 0..n {
                tile_coords.push((z, x, y));
            }
        }
    }

    let sampler = SphereTriSampler::new(world);
    let completed = AtomicUsize::new(0);

    tile_coords
        .par_iter()
        .try_for_each(|&(z, tx, ty)| -> Result<(), ExportError> {
            let n_tiles = (1u32 << (z as u32)) as f32;
            let ts = tile_size as usize;

            // Sample with 1-pixel right/bottom padding for exact seamless tile-edge derivatives!
            let sw = ts + 1;
            let sh = ts + 1;
            let mut grid: Vec<(SurfaceSample, f32, f32)> = Vec::with_capacity(sw * sh);
            let mut hint = 0u32;
            for py in 0..sh {
                let v = (ty as f32 + (py as f32 + 0.5) / ts as f32) / n_tiles;
                let merc_y = PI * (1.0 - 2.0 * v);
                let lat = merc_y.sinh().atan();
                for px in 0..sw {
                    let u = (tx as f32 + (px as f32 + 0.5) / ts as f32) / n_tiles;
                    let lon = wrap_longitude((u * 2.0 - 1.0) * PI + cfg.central_meridian_rad);
                    let dir = lat_lon_to_vec3(lat, lon);
                    grid.push((sampler.sample(dir, &mut hint), lat, lon));
                }
            }

            let mut rgba = vec![0u8; ts * ts * 4];
            for py in 0..ts {
                for px in 0..ts {
                    let (s, lat, lon) = grid[py * sw + px];
                    let sr = grid[py * sw + px + 1].0;
                    let sd = grid[(py + 1) * sw + px].0;
                    let elev_fw = ((sr.elev - s.elev).abs() + (sd.elev - s.elev).abs()).max(1.0);
                    let lake_fw = ((sr.lake_depth - s.lake_depth).abs()
                        + (sd.lake_depth - s.lake_depth).abs())
                        .max(1.0);
                    let rgb = shade_surface_sample(
                        s,
                        lat,
                        lon,
                        elev_fw,
                        lake_fw,
                        cfg.style,
                        cfg.show_plate_boundaries,
                    );
                    let off = (py * ts + px) * 4;
                    rgba[off] = rgb[0];
                    rgba[off + 1] = rgb[1];
                    rgba[off + 2] = rgb[2];
                    rgba[off + 3] = 255;
                }
            }

            let size = IntSize::from_wh(tile_size, tile_size)
                .ok_or(ExportError::InvalidDimensions(tile_size, tile_size))?;
            let mut pixmap = Pixmap::from_vec(rgba, size)
                .ok_or(ExportError::InvalidDimensions(tile_size, tile_size))?;

            if cfg.include_rivers && !world.hydrology.rivers.is_empty() {
                // Smooth zoom-appropriate tributary threshold for XYZ tiles.
                let min_flux = match z {
                    0 => 14_000.0,
                    1 => 8_500.0,
                    2 => 4_200.0,
                    3 => 1_800.0,
                    _ => 700.0,
                };
                let px_scale = (tile_size as f32 / 256.0) * (0.68 + 0.16 * z as f32).clamp(0.7, 1.8);
                let tile_origin_x = tx as f32;
                let tile_origin_y = ty as f32;

                rasterize_rivers_on_pixmap(
                    &mut pixmap,
                    world,
                    cfg.style,
                    px_scale,
                    min_flux,
                    cfg.central_meridian_rad,
                    |lat, lon| {
                        let merc = FlatProjection::WebMercator
                            .forward_centered(lat, lon, cfg.central_meridian_rad);
                        let global_x = (merc.x / (2.0 * PI) + 0.5) * n_tiles;
                        let global_y = (0.5 - merc.y / (2.0 * PI)) * n_tiles;
                        let sx = (global_x - tile_origin_x) * tile_size as f32;
                        let sy = (global_y - tile_origin_y) * tile_size as f32;
                        (sx, sy)
                    },
                );
            }

            let tile_path = output_dir
                .join(z.to_string())
                .join(tx.to_string())
                .join(format!("{ty}.png"));
            write_rgba_png(&tile_path, tile_size, tile_size, pixmap.data())?;

            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
            on_progress(done, total);
            Ok(())
        })?;

    Ok(total)
}

fn rasterize_rivers_on_pixmap<P>(
    pixmap: &mut Pixmap,
    world: &World,
    style: ExportVisualStyle,
    width_scale: f32,
    min_flux: f32,
    central_meridian_rad: f32,
    project_px: P,
) where
    P: Fn(f32, f32) -> (f32, f32),
{
    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;
    let margin = 24.0;

    let mut paint = Paint::default();
    paint.anti_alias = true;
    let (r, g, b) = match style {
        ExportVisualStyle::GoogleMaps => (140, 199, 222),
        ExportVisualStyle::TopographicAtlas => (51, 125, 194),
        ExportVisualStyle::Satellite => (36, 99, 158),
        ExportVisualStyle::Scientific(_) => (26, 77, 138),
        ExportVisualStyle::BlankOutline { fill_water_blue } => {
            if fill_water_blue {
                (70, 145, 200)
            } else {
                (24, 26, 28)
            }
        }
    };
    paint.set_color_rgba8(r, g, b, 245);

    for river in &world.hydrology.rivers {
        if river.points.len() < 2 || river.max_flux < min_flux {
            continue;
        }
        let stroke_w =
            ((0.40 + (river.max_flux / 36_000.0).sqrt() * 0.95).clamp(0.45, 2.4)) * width_scale;
        let stroke = Stroke {
            width: stroke_w,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        };

        let mut pb = PathBuilder::new();
        let mut has_seg = false;
        let mut any_visible = false;

        for seg in river.points.windows(2) {
            let a = seg[0];
            let b = seg[1];
            if river_segment_crosses_seam(a, b, central_meridian_rad) {
                if has_seg && any_visible {
                    if let Some(path) = pb.finish() {
                        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                    }
                }
                pb = PathBuilder::new();
                has_seg = false;
                any_visible = false;
                continue;
            }
            let (ax, ay) = project_px(a.lat_rad, a.lon_rad);
            let (bx, by) = project_px(b.lat_rad, b.lon_rad);

            let in_bounds = (ax >= -margin && ax <= w + margin && ay >= -margin && ay <= h + margin)
                || (bx >= -margin && bx <= w + margin && by >= -margin && by <= h + margin);
            if in_bounds {
                any_visible = true;
            }

            if !has_seg {
                pb.move_to(ax, ay);
                has_seg = true;
            }
            pb.line_to(bx, by);
        }

        if has_seg && any_visible {
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
            }
        }
    }
}

fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), ExportError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| ExportError::Png(e.to_string()))?;
    png_writer
        .write_image_data(rgba)
        .map_err(|e| ExportError::Png(e.to_string()))?;
    Ok(())
}

#[inline]
fn sample_fwidth(
    samples: &[Option<(SurfaceSample, f32, f32)>],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    elev: f32,
    lake_depth: f32,
) -> (f32, f32) {
    let rx = (px + 1).min(w - 1);
    let dy = (py + 1).min(h - 1);
    let de_x = samples[py * w + rx]
        .map(|(s, _, _)| (s.elev - elev).abs())
        .unwrap_or(0.0);
    let de_y = samples[dy * w + px]
        .map(|(s, _, _)| (s.elev - elev).abs())
        .unwrap_or(0.0);
    let dl_x = samples[py * w + rx]
        .map(|(s, _, _)| (s.lake_depth - lake_depth).abs())
        .unwrap_or(0.0);
    let dl_y = samples[dy * w + px]
        .map(|(s, _, _)| (s.lake_depth - lake_depth).abs())
        .unwrap_or(0.0);
    ((de_x + de_y).max(1.0), (dl_x + dl_y).max(1.0))
}

// ----------------------------------------------------------------------------
// CPU Shading Parity Helpers (mirroring `planet.wgsl` color ramps & hillshade)
// ----------------------------------------------------------------------------

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn srgb_to_lin(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r.powf(2.2), g.powf(2.2), b.powf(2.2))
}

#[inline]
fn compute_hillshade(slope_e: f32, slope_n: f32, strength: f32) -> f32 {
    let sx = (slope_e * (strength / 42_000.0)).clamp(-1.35, 1.35);
    let sy = (slope_n * (strength / 42_000.0)).clamp(-1.35, 1.35);
    let n = Vec3::new(-sx, -sy, 1.0).normalize();
    let l1 = Vec3::new(-0.62, 0.62, 0.48).normalize();
    let l2 = Vec3::new(-0.30, 0.78, 0.55).normalize();
    let shade = 0.65 * n.dot(l1).clamp(0.0, 1.0) + 0.35 * n.dot(l2).clamp(0.0, 1.0);
    0.68 + (1.20 - 0.68) * shade
}

fn topo_bathymetry(elev: f32) -> Vec3 {
    let trench = srgb_to_lin(0.11, 0.25, 0.46);
    let abyssal = srgb_to_lin(0.22, 0.44, 0.67);
    let bathyal = srgb_to_lin(0.35, 0.59, 0.79);
    let slope = srgb_to_lin(0.52, 0.74, 0.87);
    let shelf = srgb_to_lin(0.70, 0.86, 0.92);
    let mut c = trench.lerp(abyssal, smoothstep(-9000.0, -5400.0, elev));
    c = c.lerp(bathyal, smoothstep(-5400.0, -2900.0, elev));
    c = c.lerp(slope, smoothstep(-2900.0, -1000.0, elev));
    c = c.lerp(shelf, smoothstep(-1000.0, -40.0, elev));
    c
}

fn topo_hypsometry(elev: f32) -> Vec3 {
    let coast = srgb_to_lin(0.56, 0.73, 0.52);
    let plains = srgb_to_lin(0.75, 0.83, 0.58);
    let upland = srgb_to_lin(0.89, 0.82, 0.60);
    let highland = srgb_to_lin(0.82, 0.62, 0.42);
    let alpine = srgb_to_lin(0.62, 0.44, 0.34);
    let snow = srgb_to_lin(0.95, 0.96, 0.98);
    let mut c = coast.lerp(plains, smoothstep(0.0, 400.0, elev));
    c = c.lerp(upland, smoothstep(350.0, 1200.0, elev));
    c = c.lerp(highland, smoothstep(1150.0, 2600.0, elev));
    c = c.lerp(alpine, smoothstep(2500.0, 4400.0, elev));
    c = c.lerp(snow, smoothstep(4300.0, 6200.0, elev));
    c
}

fn topo_lake_bathymetry(depth: f32) -> Vec3 {
    let shallow = srgb_to_lin(0.70, 0.87, 0.94);
    let mid = srgb_to_lin(0.44, 0.70, 0.87);
    let deep = srgb_to_lin(0.24, 0.49, 0.73);
    let abyss = srgb_to_lin(0.14, 0.32, 0.56);
    let mut c = shallow.lerp(mid, smoothstep(5.0, 140.0, depth));
    c = c.lerp(deep, smoothstep(120.0, 580.0, depth));
    c = c.lerp(abyss, smoothstep(540.0, 2100.0, depth));
    c
}

fn sat_hash31(p_in: Vec3) -> f32 {
    let mut p = (p_in * 0.1031).fract();
    let d = p.dot(Vec3::new(p.z, p.y, p.x) + Vec3::splat(31.32));
    p += Vec3::splat(d);
    ((p.x + p.y) * p.z).fract()
}

fn sat_noise3(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let n000 = sat_hash31(i);
    let n100 = sat_hash31(i + Vec3::new(1.0, 0.0, 0.0));
    let n010 = sat_hash31(i + Vec3::new(0.0, 1.0, 0.0));
    let n110 = sat_hash31(i + Vec3::new(1.0, 1.0, 0.0));
    let n001 = sat_hash31(i + Vec3::new(0.0, 0.0, 1.0));
    let n101 = sat_hash31(i + Vec3::new(1.0, 0.0, 1.0));
    let n011 = sat_hash31(i + Vec3::new(0.0, 1.0, 1.0));
    let n111 = sat_hash31(i + Vec3::new(1.0, 1.0, 1.0));
    let nx00 = n000 + (n100 - n000) * u.x;
    let nx10 = n010 + (n110 - n010) * u.x;
    let nx01 = n001 + (n101 - n001) * u.x;
    let nx11 = n011 + (n111 - n011) * u.x;
    let nxy0 = nx00 + (nx10 - nx00) * u.y;
    let nxy1 = nx01 + (nx11 - nx01) * u.y;
    (nxy0 + (nxy1 - nxy0) * u.z) * 2.0 - 1.0
}

fn sat_fbm3(p: Vec3) -> f32 {
    sat_noise3(p) * 0.55
        + sat_noise3(p * 2.13 + Vec3::new(7.1, 13.7, 5.3)) * 0.30
        + sat_noise3(p * 4.41 + Vec3::new(19.3, 3.9, 11.7)) * 0.15
}

fn universal_coast_delta_m(n: Vec3, raw_elev: f32, slope_norm: f32, seed_off: Vec3) -> f32 {
    let band = smoothstep(-780.0, -90.0, raw_elev) * (1.0 - smoothstep(140.0, 780.0, raw_elev));
    if band <= 0.001 {
        return 0.0;
    }
    let warp = Vec3::new(
        sat_noise3(n * 22.0 + seed_off + Vec3::new(2.7, 8.1, 4.3)),
        sat_noise3(n * 22.0 + seed_off + Vec3::new(9.3, 1.7, 6.9)),
        sat_noise3(n * 22.0 + seed_off + Vec3::new(5.1, 12.4, 1.9)),
    );
    let q = n + warp * 0.015;
    let f_macro = sat_fbm3(q * 36.0 + seed_off * 0.6);
    let f_micro = sat_fbm3(q * 88.0 + seed_off * 1.2 + Vec3::new(13.1, 4.7, 9.2));
    let frac_wave = f_macro * 0.68 + f_micro * 0.32;
    let amp = (135.0 + 380.0 * slope_norm.clamp(0.0, 1.35)) * band;
    frac_wave * amp
}

fn glacial_fjord_delta_m(
    n: Vec3,
    abs_lat: f32,
    raw_elev: f32,
    slope_norm: f32,
    seed_off: Vec3,
) -> f32 {
    let fjord_lat = smoothstep(48.0, 62.0, abs_lat);
    if fjord_lat <= 0.001 {
        return 0.0;
    }
    let coast_band = smoothstep(-460.0, -85.0, raw_elev) * (1.0 - smoothstep(230.0, 660.0, raw_elev));
    if coast_band <= 0.001 {
        return 0.0;
    }
    let region = smoothstep(-0.22, 0.44, sat_fbm3(n * 4.8 + seed_off));
    let mountain_coast = 0.28 + 0.72 * smoothstep(0.06, 0.34, slope_norm);
    let strength = fjord_lat * coast_band * region * mountain_coast;
    if strength <= 0.002 {
        return 0.0;
    }

    let warp = Vec3::new(
        sat_noise3(n * 34.0 + seed_off),
        sat_noise3(n * 34.0 + seed_off + Vec3::new(11.3, 5.7, 2.9)),
        sat_noise3(n * 34.0 + seed_off + Vec3::new(4.1, 13.9, 8.3)),
    );
    let q = n + warp * 0.011;
    let ch1 = 1.0 - smoothstep(0.0, 0.24, sat_noise3(q * 58.0 + seed_off * 0.7).abs());
    let ch2 = 1.0
        - smoothstep(
            0.0,
            0.22,
            sat_noise3(q * 124.0 + seed_off * 1.3 + Vec3::new(7.1, 2.3, 9.7)).abs(),
        );
    let fjord_cut = ch1.max(ch2 * 0.72);
    let skerry = smoothstep(0.16, 0.60, sat_fbm3(q * 92.0 + seed_off * 1.1));
    (skerry * 270.0 * (1.0 - fjord_cut * 0.85) - fjord_cut * 440.0) * strength
}

fn highland_lake_fractal_delta_m(n: Vec3, base_lake_sdf: f32, seed_off: Vec3) -> f32 {
    let band = 1.0 - smoothstep(45.0, 260.0, base_lake_sdf.abs());
    if band <= 0.001 {
        return 0.0;
    }
    let warp = Vec3::new(
        sat_noise3(n * 28.0 + seed_off + Vec3::new(6.3, 1.9, 10.4)),
        sat_noise3(n * 28.0 + seed_off + Vec3::new(12.1, 7.4, 3.2)),
        sat_noise3(n * 28.0 + seed_off + Vec3::new(3.8, 14.5, 8.7)),
    );
    let q = n + warp * 0.013;
    let wave = sat_fbm3(q * 48.0 + seed_off * 0.85) * 0.68
        + sat_noise3(q * 112.0 + seed_off * 1.4) * 0.32;
    wave * 95.0 * band
}

fn glacial_lakeland_sdf_m(
    n: Vec3,
    abs_lat: f32,
    eff_elev: f32,
    rain_mm: f32,
    temp_c: f32,
    slope_norm: f32,
    seed_off: Vec3,
) -> f32 {
    let shield_lat = smoothstep(46.0, 56.0, abs_lat) * (1.0 - smoothstep(70.0, 77.0, abs_lat));
    let shield_elev = smoothstep(22.0, 80.0, eff_elev) * (1.0 - smoothstep(320.0, 680.0, eff_elev));
    let shield_flat = 1.0 - smoothstep(0.14, 0.34, slope_norm);
    let shield_wet = smoothstep(260.0, 480.0, rain_mm) * smoothstep(-8.0, -1.0, temp_c);
    let phys_ok = shield_lat.min(shield_elev).min(shield_flat.min(shield_wet));
    if phys_ok <= 0.005 {
        return -500.0;
    }

    let reg_mask = smoothstep(-0.18, 0.26, sat_fbm3(n * 6.2 + seed_off + Vec3::new(21.7, 8.3, 14.9)));
    let lake_zone = phys_ok * reg_mask;
    if lake_zone <= 0.005 {
        return -500.0;
    }

    let sheared = Vec3::new(
        n.x * 1.75 + n.z * 0.55,
        n.y * 1.15,
        n.z * 0.78 - n.x * 0.55,
    );
    let lw = Vec3::new(
        sat_noise3(n * 42.0 + seed_off + Vec3::new(3.1, 9.7, 15.2)),
        sat_noise3(n * 42.0 + seed_off + Vec3::new(14.3, 2.1, 7.8)),
        sat_noise3(n * 42.0 + seed_off + Vec3::new(6.9, 17.4, 4.3)),
    );
    let ql = sheared + lw * 0.013;

    let med_val = sat_fbm3(ql * 36.0 + seed_off * 0.8);
    let med_sdf = (med_val - (0.95 + (0.41 - 0.95) * lake_zone)) * 320.0;

    let fine_val = sat_noise3(ql * 84.0 + seed_off * 1.4) * 0.70
        + sat_noise3(ql * 168.0 + seed_off * 2.1) * 0.30;
    let fine_sdf = (fine_val - (0.95 + (0.44 - 0.95) * lake_zone)) * 240.0;
    med_sdf.max(fine_sdf)
}

fn satellite_land_albedo(
    n: Vec3,
    lat_deg: f32,
    elev: f32,
    temp_c: f32,
    rain_mm: f32,
    slope_norm: f32,
) -> Vec3 {
    let detail = sat_fbm3(n * 22.0);
    let micro = sat_fbm3(n * 68.0);
    let abs_lat = lat_deg.abs();

    let aridity_ref = (20.0 * temp_c.max(0.0) + 280.0).max(260.0);
    let moist = (rain_mm + detail * 95.0 + micro * 35.0) / aridity_ref;
    let warmth = smoothstep(5.0, 23.0, temp_c);

    let hot_desert = srgb_to_lin(0.80, 0.71, 0.51)
        .lerp(srgb_to_lin(0.73, 0.60, 0.42), (0.5 + 0.45 * detail).clamp(0.0, 1.0));
    let cool_desert = srgb_to_lin(0.70, 0.65, 0.52)
        .lerp(srgb_to_lin(0.63, 0.57, 0.45), (0.5 + 0.45 * detail).clamp(0.0, 1.0));
    let desert_col = cool_desert.lerp(hot_desert, warmth);

    let steppe_col = srgb_to_lin(0.55, 0.59, 0.36)
        .lerp(srgb_to_lin(0.62, 0.60, 0.34), warmth)
        * (0.95 + 0.09 * micro);
    let temp_forest = srgb_to_lin(0.28, 0.48, 0.21)
        .lerp(srgb_to_lin(0.43, 0.57, 0.26), (0.48 + 0.42 * detail).clamp(0.0, 1.0))
        * (0.94 + 0.10 * micro);
    let rainforest = srgb_to_lin(0.14, 0.36, 0.15)
        .lerp(srgb_to_lin(0.20, 0.42, 0.18), (0.5 + 0.40 * detail).clamp(0.0, 1.0))
        * (0.95 + 0.09 * micro);

    let mut veg = desert_col.lerp(steppe_col, smoothstep(0.38, 0.72, moist));
    veg = veg.lerp(temp_forest, smoothstep(0.66, 1.12, moist));
    let tropical_weight = smoothstep(1.35, 2.15, moist) * smoothstep(15.0, 22.0, temp_c);
    veg = veg.lerp(rainforest, tropical_weight);

    let taiga_col = srgb_to_lin(0.20, 0.35, 0.21)
        .lerp(srgb_to_lin(0.27, 0.40, 0.24), (0.5 + 0.4 * detail).clamp(0.0, 1.0));
    let tundra_col = srgb_to_lin(0.47, 0.50, 0.38)
        .lerp(srgb_to_lin(0.54, 0.52, 0.43), (0.5 + 0.4 * detail).clamp(0.0, 1.0));
    let snow_col = srgb_to_lin(0.92, 0.95, 0.98);

    let taiga_t = smoothstep(6.0, -0.5, temp_c + detail * 1.2) * smoothstep(0.42, 0.85, moist);
    veg = veg.lerp(taiga_col, taiga_t * 0.85);
    let tundra_t = smoothstep(-0.8, -6.8, temp_c + detail * 1.4);
    veg = veg.lerp(tundra_col, tundra_t * 0.88);

    let upland_brown = srgb_to_lin(0.56, 0.48, 0.36)
        .lerp(srgb_to_lin(0.46, 0.41, 0.34), (0.5 + 0.45 * micro).clamp(0.0, 1.0));
    let alpine_rock = srgb_to_lin(0.46, 0.42, 0.37)
        .lerp(srgb_to_lin(0.36, 0.34, 0.32), (0.5 + 0.45 * detail).clamp(0.0, 1.0));
    let hill_rock = smoothstep(1900.0, 3550.0, elev + detail * 300.0);
    let steep_rock = smoothstep(0.34, 0.95, slope_norm) * smoothstep(1050.0, 2100.0, elev);
    let rock_blend = (hill_rock * 0.88).max(steep_rock * 0.80).clamp(0.0, 1.0);
    let rock_col = upland_brown.lerp(alpine_rock, smoothstep(2800.0, 4600.0, elev + micro * 220.0));
    let mut col = veg.lerp(rock_col, rock_blend);

    let snowline_m = 4650.0
        + (2100.0 - 4650.0) * smoothstep(22.0, 68.0, abs_lat)
        + detail * 320.0
        + micro * 150.0;
    let cliff_shed = 1.0 - smoothstep(0.70, 1.40, slope_norm) * 0.45;
    let alpine_snow = smoothstep(snowline_m, snowline_m + 1050.0, elev) * cliff_shed;
    let polar_ice = smoothstep(-7.2, -13.5, temp_c + detail * 1.6)
        * smoothstep(58.0, 72.0, abs_lat + detail * 3.0);
    col = col.lerp(snow_col, alpine_snow.max(polar_ice).clamp(0.0, 0.94));
    col
}

fn koppen_color(biome_id: u8) -> Vec3 {
    match biome_id {
        1 => srgb_to_lin(0.102, 0.478, 0.263),  // Tropical Rainforest
        2 => srgb_to_lin(0.176, 0.620, 0.349),  // Tropical Monsoon
        3 => srgb_to_lin(0.898, 0.710, 0.345),  // Savanna
        4 => srgb_to_lin(0.910, 0.608, 0.357),  // Hot Desert
        5 => srgb_to_lin(0.969, 0.843, 0.725),  // Cold Desert
        6 => srgb_to_lin(0.984, 0.878, 0.482),  // Semidesert
        7 => srgb_to_lin(0.953, 0.961, 0.847),  // Grass Steppe
        8 => srgb_to_lin(0.953, 0.576, 0.145),  // Mediterranean
        9 => srgb_to_lin(0.376, 0.745, 0.486),  // Subtropical Forest
        10 => srgb_to_lin(0.278, 0.702, 0.384), // Atlantic Forest
        11 => srgb_to_lin(0.525, 0.780, 0.557), // Central Mixed Forest
        12 => srgb_to_lin(0.729, 0.878, 0.769), // Eastern Mixed Forest
        13 => srgb_to_lin(0.573, 0.659, 0.325), // Boreal Forest (Taiga)
        14 => srgb_to_lin(0.608, 0.525, 0.737), // Tundra
        15 => srgb_to_lin(0.957, 0.969, 0.980), // Ice Sheet
        16 => srgb_to_lin(0.463, 0.494, 0.212), // Montane Forest & Meadow
        _ => srgb_to_lin(0.722, 0.867, 0.949),  // Ocean
    }
}

fn hsv_to_lin(h: f32, s: f32, v: f32) -> Vec3 {
    let px = ((h + 1.0).fract() * 6.0 - 3.0).abs();
    let py = ((h + 2.0 / 3.0).fract() * 6.0 - 3.0).abs();
    let pz = ((h + 1.0 / 3.0).fract() * 6.0 - 3.0).abs();
    let r = v * (1.0 + ((px - 1.0).clamp(0.0, 1.0) - 1.0) * s);
    let g = v * (1.0 + ((py - 1.0).clamp(0.0, 1.0) - 1.0) * s);
    let b = v * (1.0 + ((pz - 1.0).clamp(0.0, 1.0) - 1.0) * s);
    srgb_to_lin(r, g, b)
}

fn shade_surface_sample(
    s: SurfaceSample,
    lat_rad: f32,
    lon_rad: f32,
    coast_fw: f32,
    lake_fw: f32,
    style: ExportVisualStyle,
    show_plate_bounds: bool,
) -> [u8; 3] {
    let paper_ink = srgb_to_lin(0.094, 0.102, 0.110);
    let ochre = srgb_to_lin(0.949, 0.757, 0.306);

    let land_mask = smoothstep(0.0, coast_fw * 0.95, s.elev);
    let coast_stroke = if s.elev > 0.0 {
        (1.0 - smoothstep(coast_fw * 0.35, coast_fw * 1.75, s.elev))
            * smoothstep(0.0, coast_fw * 0.45, s.elev)
    } else {
        0.0
    };

    let lake_sdf = s.lake_depth;
    let lake_depth_pos = lake_sdf.max(0.0);
    let lake_mask = smoothstep(0.0, lake_fw * 0.95, lake_sdf);
    let lake_shore = if lake_sdf > 0.0 {
        (1.0 - smoothstep(lake_fw * 0.35, lake_fw * 1.75, lake_sdf))
            * smoothstep(0.0, lake_fw * 0.45, lake_sdf)
    } else {
        0.0
    };

    let mut color = match style {
        ExportVisualStyle::BlankOutline { fill_water_blue } => {
            let shore = coast_stroke.max(lake_shore * land_mask);
            let water_col = if fill_water_blue {
                srgb_to_lin(198.0 / 255.0, 228.0 / 255.0, 246.0 / 255.0)
            } else {
                Vec3::ONE
            };
            let base = water_col.lerp(Vec3::ONE, land_mask).lerp(water_col, lake_mask * land_mask);
            base.lerp(Vec3::ZERO, shore)
        }
        ExportVisualStyle::GoogleMaps => {
            let gm_ocean = srgb_to_lin(0.667, 0.827, 0.875);
            let gm_shelf = srgb_to_lin(0.715, 0.858, 0.898);
            let gm_land = srgb_to_lin(0.961, 0.953, 0.937);
            let gm_veg = srgb_to_lin(0.847, 0.918, 0.824);
            let gm_alpine = srgb_to_lin(0.905, 0.890, 0.858);
            let gm_ice = srgb_to_lin(0.965, 0.978, 0.992);

            let ocean_col = gm_ocean.lerp(gm_shelf, smoothstep(-1400.0, -40.0, s.elev) * 0.55);
            let veg_blend =
                smoothstep(300.0, 1450.0, s.rain_mm) * (1.0 - smoothstep(2400.0, 4200.0, s.elev));
            let mut land_col = gm_land.lerp(gm_veg, veg_blend * 0.86);
            land_col = land_col.lerp(gm_alpine, smoothstep(2200.0, 4600.0, s.elev) * 0.65);
            if s.biome_id == 15 {
                land_col = land_col.lerp(gm_ice, 0.85);
            }
            let hill = compute_hillshade(s.slope_e, s.slope_n, 0.65);
            let mut c = ocean_col.lerp(land_col * hill, land_mask);
            c = c.lerp(gm_ocean, lake_mask * land_mask);
            let shore = coast_stroke.max(lake_shore * land_mask);
            c.lerp(srgb_to_lin(0.45, 0.62, 0.70), shore * 0.78)
        }
        ExportVisualStyle::TopographicAtlas => {
            let sea_col = topo_bathymetry(s.elev);
            let land_col = topo_hypsometry(s.elev);
            let lake_col = topo_lake_bathymetry(lake_depth_pos);
            let sea_hill = compute_hillshade(s.slope_e, s.slope_n, 0.85);
            let land_hill = compute_hillshade(s.slope_e, s.slope_n, 1.85);
            let mut c = (sea_col * sea_hill).lerp(land_col * land_hill, land_mask);
            c = c.lerp(lake_col * (1.0 + (sea_hill - 1.0) * 0.45), lake_mask * land_mask);
            let shore = coast_stroke.max(lake_shore * land_mask);
            c.lerp(paper_ink, shore * 0.78)
        }
        ExportVisualStyle::Satellite => {
            let n = Vec3::new(
                lat_rad.cos() * lon_rad.sin(),
                lat_rad.sin(),
                lat_rad.cos() * lon_rad.cos(),
            );
            let sea_tex = sat_fbm3(n * 18.0);
            let sat_abyss = srgb_to_lin(0.05, 0.14, 0.34);
            let sat_deep = srgb_to_lin(0.08, 0.23, 0.47);
            let sat_mid = srgb_to_lin(0.14, 0.37, 0.61);
            let sat_shelf = srgb_to_lin(0.31, 0.63, 0.78);
            let sat_shoal = srgb_to_lin(0.45, 0.76, 0.85);
            let mut ocean = sat_abyss.lerp(sat_deep, smoothstep(-6800.0, -3000.0, s.elev));
            ocean = ocean.lerp(sat_mid, smoothstep(-2900.0, -950.0, s.elev));
            ocean = ocean.lerp(sat_shelf, smoothstep(-950.0, -190.0, s.elev));
            ocean = ocean.lerp(sat_shoal, smoothstep(-200.0, -15.0, s.elev));
            let sea_hill = compute_hillshade(s.slope_e, s.slope_n, 0.55);
            ocean *= (0.92 + 0.15 * ((sea_hill - 0.68) / 0.52)) * (0.97 + 0.05 * sea_tex);

            let slope_norm = (s.slope_e * s.slope_e + s.slope_n * s.slope_n).sqrt() / 42_000.0;
            let land = satellite_land_albedo(
                n,
                lat_rad.to_degrees(),
                s.elev,
                s.temp_c,
                s.rain_mm,
                slope_norm,
            );
            let micro_amp = smoothstep(250.0, 2200.0, s.elev) * 5800.0;
            let ms_e = sat_fbm3(n * 82.0) * micro_amp;
            let ms_n = sat_fbm3(n * 82.0 + Vec3::new(17.3, 9.1, 23.7)) * micro_amp;
            let hill = compute_hillshade(s.slope_e + ms_e, s.slope_n + ms_n, 1.38);

            let mut c = ocean.lerp(land * hill, land_mask);
            let sat_lake = srgb_to_lin(0.32, 0.63, 0.77)
                .lerp(srgb_to_lin(0.11, 0.28, 0.50), smoothstep(15.0, 680.0, lake_depth_pos));
            c = c.lerp(sat_lake, lake_mask * land_mask);
            c
        }
        ExportVisualStyle::Scientific(layer) => {
            let hill = compute_hillshade(s.slope_e, s.slope_n, 1.15);
            let mut c = match layer {
                0 => {
                    let base = hsv_to_lin(s.plate_color, 0.52, 0.78);
                    let mut pcol = (base * 0.62).lerp(base * 1.05, land_mask) * hill;
                    pcol = pcol.lerp(paper_ink, coast_stroke * 0.55);
                    pcol.lerp(paper_ink, smoothstep(0.35, 0.85, s.plate_boundary) * 0.82)
                }
                1 => {
                    let t = ((s.elev + 8500.0) / 16_000.0).clamp(0.0, 1.0);
                    let hm = hsv_to_lin(0.68 - t * 0.68, 0.78, 0.90) * hill;
                    hm.lerp(paper_ink, coast_stroke * 0.85)
                }
                2 => {
                    let dry = srgb_to_lin(0.86, 0.75, 0.49);
                    let semi = srgb_to_lin(0.72, 0.84, 0.52);
                    let mod_r = srgb_to_lin(0.32, 0.72, 0.58);
                    let wet = srgb_to_lin(0.14, 0.48, 0.72);
                    let deluge = srgb_to_lin(0.10, 0.21, 0.58);
                    let mut r = dry.lerp(semi, smoothstep(80.0, 450.0, s.rain_mm));
                    r = r.lerp(mod_r, smoothstep(420.0, 1100.0, s.rain_mm));
                    r = r.lerp(wet, smoothstep(1050.0, 1950.0, s.rain_mm));
                    r = r.lerp(deluge, smoothstep(1900.0, 3200.0, s.rain_mm));
                    (r * 0.62).lerp(r * hill, land_mask).lerp(paper_ink, coast_stroke * 0.72)
                }
                3 => {
                    let polar = srgb_to_lin(0.22, 0.25, 0.66);
                    let cold = srgb_to_lin(0.24, 0.64, 0.88);
                    let mild = srgb_to_lin(0.58, 0.84, 0.52);
                    let warm = srgb_to_lin(0.96, 0.80, 0.28);
                    let hot = srgb_to_lin(0.84, 0.20, 0.14);
                    let mut tc = polar.lerp(cold, smoothstep(-30.0, -5.0, s.temp_c));
                    tc = tc.lerp(mild, smoothstep(-5.0, 11.0, s.temp_c));
                    tc = tc.lerp(warm, smoothstep(11.0, 22.0, s.temp_c));
                    tc = tc.lerp(hot, smoothstep(22.0, 33.0, s.temp_c));
                    (tc * 0.78).lerp(tc * hill, land_mask).lerp(paper_ink, coast_stroke * 0.72)
                }
                4 => {
                    let k = koppen_color(s.biome_id);
                    let ocean_n = srgb_to_lin(0.82, 0.88, 0.93);
                    ocean_n
                        .lerp(k * (0.82 + 0.18 * hill), land_mask)
                        .lerp(paper_ink, coast_stroke * 0.78)
                }
                _ => {
                    let warm_cur = srgb_to_lin(0.92, 0.36, 0.20);
                    let neut_cur = srgb_to_lin(0.24, 0.48, 0.68);
                    let cold_cur = srgb_to_lin(0.10, 0.25, 0.65);
                    let ocean_cur = if s.current_c >= 0.0 {
                        neut_cur.lerp(warm_cur, (s.current_c / 4.0).clamp(0.0, 1.0))
                    } else {
                        neut_cur.lerp(cold_cur, (-s.current_c / 4.0).clamp(0.0, 1.0))
                    };
                    let w_speed = Vec2::new(s.wind_zonal, s.wind_meridional).length().clamp(0.0, 1.2);
                    let land_w = srgb_to_lin(0.20, 0.62, 0.70)
                        .lerp(srgb_to_lin(0.88, 0.68, 0.24), smoothstep(-0.25, 0.25, s.wind_zonal))
                        * (0.65 + 0.45 * w_speed);
                    let lat_deg = lat_rad.to_degrees();
                    let lon_deg = lon_rad.to_degrees();
                    let phase = (lon_deg * s.wind_meridional - lat_deg * s.wind_zonal) * 0.45;
                    let stripe = smoothstep(0.72, 0.96, phase.sin().abs()) * w_speed * 0.28;
                    ocean_cur
                        .lerp(land_w * hill, land_mask)
                        .lerp(Vec3::ONE, stripe)
                        .lerp(paper_ink, coast_stroke * 0.75)
                }
            };
            let _ = &mut c;
            c
        }
    };

    if show_plate_bounds && style != ExportVisualStyle::Scientific(0) {
        let bound = smoothstep(0.40, 0.88, s.plate_boundary);
        color = color.lerp(ochre, bound * 0.72);
    }

    let r = (color.x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
    let g = (color.y.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
    let b = (color.z.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn export_projection_heightmap_and_xyz_tiles_produce_valid_pngs() {
        let world = World::with_level(2026_0808, 4);
        let tmp_dir = std::env::temp_dir().join("lithosphere_phase5_export_test");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        // 1. 2D Robinson projection PNG with tiny-skia rivers
        let rob_path = tmp_dir.join("robinson.png");
        export_projection_png(
            &world,
            &rob_path,
            &ProjectionExportConfig {
                projection: FlatProjection::Robinson,
                style: ExportVisualStyle::GoogleMaps,
                width: 256,
                height: 128,
                include_rivers: true,
                show_plate_boundaries: false,
                dark_background: false,
                central_meridian_rad: 0.0,
            },
        )
        .expect("export Robinson PNG");
        let rob_bytes = fs::read(&rob_path).unwrap();
        assert_eq!(&rob_bytes[0..8], b"\x89PNG\r\n\x1a\n");

        // 2. 16-bit grayscale heightmap PNG
        let hm_path = tmp_dir.join("heightmap_16bit.png");
        export_heightmap_16bit_png(&world, &hm_path, 128, 64).expect("export 16-bit heightmap");
        let hm_file = File::open(&hm_path).unwrap();
        let hm_dec = png::Decoder::new(std::io::BufReader::new(hm_file));
        let reader = hm_dec.read_info().expect("decode 16-bit PNG header");
        assert_eq!(reader.info().bit_depth, png::BitDepth::Sixteen);
        assert_eq!(reader.info().color_type, png::ColorType::Grayscale);
        assert_eq!(reader.info().width, 128);
        assert_eq!(reader.info().height, 64);

        // 3. Parallel EPSG:3857 XYZ slippy map tiles (z=0..=1 => 1 + 4 = 5 tiles)
        let tiles_dir = tmp_dir.join("tiles");
        let progress_hits = AtomicUsize::new(0);
        let count = export_xyz_tiles(
            &world,
            &tiles_dir,
            &XyzTileExportConfig {
                style: ExportVisualStyle::GoogleMaps,
                min_zoom: 0,
                max_zoom: 1,
                tile_size: 128,
                include_rivers: true,
                show_plate_boundaries: false,
                central_meridian_rad: 0.0,
            },
            |_done, _total| {
                progress_hits.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("export XYZ tiles");
        assert_eq!(count, 5);
        assert_eq!(progress_hits.load(Ordering::Relaxed), 5);
        assert!(tiles_dir.join("0").join("0").join("0.png").exists());
        assert!(tiles_dir.join("1").join("1").join("1.png").exists());

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn blank_outline_export_is_pure_white_with_black_outlines_and_sea_level_aware() {
        let mut world =
            World::with_level_and_config(2026_0505, 4, crate::TectonicConfig::fresh());
        let tmp_dir = std::env::temp_dir().join("lithosphere_outline_test");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let cfg = ProjectionExportConfig {
            projection: FlatProjection::Equirectangular,
            style: ExportVisualStyle::BlankOutline {
                fill_water_blue: false,
            },
            width: 256,
            height: 128,
            include_rivers: false,
            show_plate_boundaries: false,
            dark_background: false,
            central_meridian_rad: 0.0,
        };

        let out_0 = tmp_dir.join("outline_0m.png");
        export_projection_png(&world, &out_0, &cfg).expect("export blank outline 0m");

        // Decode and verify every pixel is strictly pure white (#FFFFFF) or pure black (#000000).
        let dec = png::Decoder::new(std::io::BufReader::new(File::open(&out_0).unwrap()));
        let mut reader = dec.read_info().unwrap();
        let mut buf_0 = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf_0).unwrap();
        let pixels_0 = &buf_0[..info.buffer_size()];
        let mut black_0 = 0usize;
        let mut white_0 = 0usize;
        for px in pixels_0.chunks_exact(4) {
            assert_eq!(px[3], 255);
            if px[0] == 0 && px[1] == 0 && px[2] == 0 {
                black_0 += 1;
            } else if px[0] == 255 && px[1] == 255 && px[2] == 255 {
                white_0 += 1;
            } else {
                panic!("Expected strictly pure black or pure white pixel, got {px:?}");
            }
        }
        assert!(black_0 > 200, "Expected crisp black coastline outlines, got {black_0} px");
        assert!(white_0 > black_0 * 5, "Expected predominantly pure white canvas");

        // Raise sea level by +500 m and verify the exported outlines shift accordingly!
        world.climate_config.sea_level_offset_m = 500.0;
        world.hydrology_config.sea_level_offset_m = 500.0;
        world.rebuild_surface_and_hydrology();

        let out_500 = tmp_dir.join("outline_500m.png");
        export_projection_png(&world, &out_500, &cfg).expect("export blank outline +500m");
        let dec2 = png::Decoder::new(std::io::BufReader::new(File::open(&out_500).unwrap()));
        let mut reader2 = dec2.read_info().unwrap();
        let mut buf_500 = vec![0u8; reader2.output_buffer_size().unwrap()];
        let info2 = reader2.next_frame(&mut buf_500).unwrap();
        assert_ne!(
            &buf_0[..info.buffer_size()],
            &buf_500[..info2.buffer_size()],
            "Expected BlankOutline export to respond to sea_level_offset_m"
        );

        // Verify optional light-blue water fill (#C6E4F6) keeps land white and outlines black.
        let cfg_blue = ProjectionExportConfig {
            style: ExportVisualStyle::BlankOutline {
                fill_water_blue: true,
            },
            ..cfg
        };
        let out_blue = tmp_dir.join("outline_blue.png");
        export_projection_png(&world, &out_blue, &cfg_blue).expect("export blue water outline");
        let dec3 = png::Decoder::new(std::io::BufReader::new(File::open(&out_blue).unwrap()));
        let mut reader3 = dec3.read_info().unwrap();
        let mut buf_blue = vec![0u8; reader3.output_buffer_size().unwrap()];
        let info3 = reader3.next_frame(&mut buf_blue).unwrap();
        let mut blue_px = 0usize;
        for px in buf_blue[..info3.buffer_size()].chunks_exact(4) {
            if px == [198, 228, 246, 255] {
                blue_px += 1;
            } else {
                assert!(
                    px == [0, 0, 0, 255] || px == [255, 255, 255, 255],
                    "Unexpected pixel color in blue-water outline export: {px:?}"
                );
            }
        }
        assert!(blue_px > 5000, "Expected light-blue water fill pixels, got {blue_px}");

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
