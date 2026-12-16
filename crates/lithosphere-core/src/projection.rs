//! Cartographic 2D map projections (Web Mercator EPSG:3857, Equirectangular, Robinson, Mollweide)
//! and antimeridian/polar mesh splitting for tear-free flat and morphed rendering.
//!
//! All projections map `(lat_rad, lon_rad)` into radian-scale 2D coordinates `(x, y)` where:
//! - `(0, 0)` is the intersection of the Equator and Prime Meridian (`lat = 0°, lon = 0°`).
//! - Along the Equator, `lon in [-PI, +PI]` maps to `x in [-PI, +PI]`.
//! - `+X` points East, `+Y` points North (matching our 3D CCW triangle winding).

use crate::sphere::{NO_NEIGHBOR, lat_lon_to_vec3, vec3_to_lat_lon};
use crate::world::{PhysicalPlanet, World};
use glam::{Vec2, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Standard Web Mercator (EPSG:3857) latitude cutoff: `atan(sinh(PI)) ≈ 85.05112878°`.
/// At this latitude, `y = ±PI`, forming a clean `[-PI, +PI] x [-PI, +PI]` square.
pub const MAX_MERCATOR_LAT_RAD: f32 = 1.484_422_2; // 85.05112878 deg

/// Robinson 1974 lookup table: parallel length (`PLEN`) at 5° latitude intervals from 0° to 90°.
pub const ROBINSON_PLEN: [f32; 19] = [
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962, 0.8679, 0.8350,
    0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
];

/// Robinson 1974 lookup table: distance from equator (`PDFE`) at 5° latitude intervals from 0° to 90°.
pub const ROBINSON_PDFE: [f32; 19] = [
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571, 0.6176, 0.6769,
    0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
];

/// Robinson vertical scale factor (`1.3523 / 0.8487`) when horizontal equator half-width is `PI`.
pub const ROBINSON_Y_SCALE: f32 = 1.3523 / 0.8487;

/// Equal Earth normalization factor so equator half-width equals `PI` (`(3 * A1) / (2 * sqrt(3))`).
pub const EQUAL_EARTH_NORM: f32 = 1.160_702_6;
/// Equal Earth maximum `|y|` extent at `±90°` in radian-scale map coordinates.
pub const EQUAL_EARTH_MAX_Y: f32 = 1.529_064;

/// Winkel Tripel normalization factor so equator half-width equals `PI` (`PI / (1 + PI/2)`).
pub const WINKEL_TRIPEL_NORM: f32 = 1.222_030_2;
/// Winkel Tripel maximum `|y|` extent at `±90°` in radian-scale map coordinates.
pub const WINKEL_TRIPEL_MAX_Y: f32 = 1.919_560_5;

/// Supported live 2D flat map projections (Section 6.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlatProjection {
    #[default]
    WebMercator,
    Equirectangular,
    Robinson,
    Mollweide,
    EqualEarth,
    WinkelTripel,
}

impl FlatProjection {
    pub const ALL: [Self; 6] = [
        Self::WebMercator,
        Self::Equirectangular,
        Self::Robinson,
        Self::Mollweide,
        Self::EqualEarth,
        Self::WinkelTripel,
    ];

    /// Shader uniform ID matching `shaders/planet.wgsl`.
    pub const fn shader_id(self) -> u32 {
        match self {
            Self::WebMercator => 0,
            Self::Equirectangular => 1,
            Self::Robinson => 2,
            Self::Mollweide => 3,
            Self::EqualEarth => 4,
            Self::WinkelTripel => 5,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::WebMercator => "Web Mercator (EPSG:3857)",
            Self::Equirectangular => "Equirectangular",
            Self::Robinson => "Robinson",
            Self::Mollweide => "Mollweide",
            Self::EqualEarth => "Equal Earth",
            Self::WinkelTripel => "Winkel Tripel",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::WebMercator => "Mercator",
            Self::Equirectangular => "Equirect",
            Self::Robinson => "Robinson",
            Self::Mollweide => "Mollweide",
            Self::EqualEarth => "Eq. Earth",
            Self::WinkelTripel => "Winkel",
        }
    }

    /// Maximum `|y|` extent of the projection in radian-scale map coordinates.
    pub const fn max_y(self) -> f32 {
        match self {
            Self::WebMercator => PI,
            Self::Equirectangular => FRAC_PI_2,
            Self::Robinson => ROBINSON_Y_SCALE,
            Self::Mollweide => FRAC_PI_2,
            Self::EqualEarth => EQUAL_EARTH_MAX_Y,
            Self::WinkelTripel => WINKEL_TRIPEL_MAX_Y,
        }
    }

    /// Projects spherical `(lat_rad, lon_rad)` to 2D map coordinates `(x, y)` centered on `0°`.
    pub fn forward(self, lat_rad: f32, lon_rad: f32) -> Vec2 {
        let lon = lon_rad.clamp(-PI, PI);
        match self {
            Self::WebMercator => {
                let lat = lat_rad.clamp(-MAX_MERCATOR_LAT_RAD, MAX_MERCATOR_LAT_RAD);
                let y = (FRAC_PI_4 + 0.5 * lat).tan().ln();
                Vec2::new(lon, y)
            }
            Self::Equirectangular => Vec2::new(lon, lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2)),
            Self::Robinson => {
                let (plen, pdfe) = robinson_table_eval(lat_rad.abs());
                let x = plen * lon;
                let y = lat_rad.signum() * ROBINSON_Y_SCALE * pdfe;
                Vec2::new(x, y)
            }
            Self::Mollweide => {
                let theta = solve_mollweide_theta(lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2));
                let x = lon * theta.cos();
                let y = FRAC_PI_2 * theta.sin();
                Vec2::new(x, y)
            }
            Self::EqualEarth => {
                const A1: f32 = 1.340_264;
                const A2: f32 = -0.081_106;
                const A3: f32 = 0.000_893;
                const A4: f32 = 0.003_796;
                const SQRT3: f32 = 1.732_050_8;
                const HALF_SQRT3: f32 = 0.866_025_4;
                let lat = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
                let theta = (HALF_SQRT3 * lat.sin()).clamp(-1.0, 1.0).asin();
                let t2 = theta * theta;
                let t6 = t2 * t2 * t2;
                let t8 = t6 * t2;
                let denom = A1 + 3.0 * A2 * t2 + 7.0 * A3 * t6 + 9.0 * A4 * t8;
                let x = EQUAL_EARTH_NORM * (2.0 * SQRT3 * lon * theta.cos()) / (3.0 * denom);
                let y = EQUAL_EARTH_NORM * theta * (A1 + A2 * t2 + A3 * t6 + A4 * t8);
                Vec2::new(x, y)
            }
            Self::WinkelTripel => {
                const COS_PHI1: f32 = 2.0 / PI;
                let lat = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
                let alpha = (lat.cos() * (0.5 * lon).cos()).clamp(-1.0, 1.0).acos();
                let sinc = if alpha < 1e-5 { 1.0 } else { alpha.sin() / alpha };
                let x = WINKEL_TRIPEL_NORM
                    * 0.5
                    * (lon * COS_PHI1 + (2.0 * lat.cos() * (0.5 * lon).sin()) / sinc);
                let y = WINKEL_TRIPEL_NORM * 0.5 * (lat + lat.sin() / sinc);
                Vec2::new(x, y)
            }
        }
    }

    /// Projects spherical `(lat_rad, lon_rad)` to 2D map coordinates `(x, y)` centered on `central_meridian_rad`.
    #[inline]
    pub fn forward_centered(self, lat_rad: f32, lon_rad: f32, central_meridian_rad: f32) -> Vec2 {
        self.forward(lat_rad, wrap_longitude(lon_rad - central_meridian_rad))
    }

    /// Inverts 2D map coordinates `(x, y)` back to spherical `(lat_rad, lon_rad)` for a map centered on `central_meridian_rad`.
    #[inline]
    pub fn inverse_centered(self, xy: Vec2, central_meridian_rad: f32) -> Option<(f32, f32)> {
        let (lat, lon_map) = self.inverse(xy)?;
        Some((lat, wrap_longitude(lon_map + central_meridian_rad)))
    }

    /// Inverts 2D map coordinates `(x, y)` back to spherical `(lat_rad, lon_rad)`.
    /// Returns `None` when `(x, y)` falls outside the valid boundary of the projection.
    pub fn inverse(self, xy: Vec2) -> Option<(f32, f32)> {
        let (x, y) = (xy.x, xy.y);
        match self {
            Self::WebMercator => {
                if x.abs() > PI + 1e-4 || y.abs() > PI + 1e-4 {
                    return None;
                }
                let lon = x.clamp(-PI, PI);
                let lat = (2.0 * y.clamp(-PI, PI).exp().atan() - FRAC_PI_2)
                    .clamp(-MAX_MERCATOR_LAT_RAD, MAX_MERCATOR_LAT_RAD);
                Some((lat, lon))
            }
            Self::Equirectangular => {
                if x.abs() > PI + 1e-4 || y.abs() > FRAC_PI_2 + 1e-4 {
                    return None;
                }
                Some((y.clamp(-FRAC_PI_2, FRAC_PI_2), x.clamp(-PI, PI)))
            }
            Self::Robinson => {
                if y.abs() > ROBINSON_Y_SCALE + 1e-4 {
                    return None;
                }
                let pdfe_target = (y.abs() / ROBINSON_Y_SCALE).clamp(0.0, 1.0);
                let abs_lat = robinson_inverse_pdfe(pdfe_target);
                let (plen, _) = robinson_table_eval(abs_lat);
                let max_x = plen * PI;
                if x.abs() > max_x + 1e-4 {
                    return None;
                }
                let lon = (x / plen).clamp(-PI, PI);
                let lat = if y < 0.0 { -abs_lat } else { abs_lat };
                Some((lat, lon))
            }
            Self::Mollweide => {
                if y.abs() > FRAC_PI_2 + 1e-4 {
                    return None;
                }
                let sin_theta = (y / FRAC_PI_2).clamp(-1.0, 1.0);
                let theta = sin_theta.asin();
                let cos_theta = theta.cos();
                let max_x = PI * cos_theta;
                if x.abs() > max_x + 1e-4 {
                    return None;
                }
                let lon = if cos_theta > 1e-5 {
                    (x / cos_theta).clamp(-PI, PI)
                } else {
                    0.0
                };
                let sin_lat = ((2.0 * theta + (2.0 * theta).sin()) / PI).clamp(-1.0, 1.0);
                Some((sin_lat.asin(), lon))
            }
            Self::EqualEarth => {
                const A1: f32 = 1.340_264;
                const A2: f32 = -0.081_106;
                const A3: f32 = 0.000_893;
                const A4: f32 = 0.003_796;
                const SQRT3: f32 = 1.732_050_8;
                const HALF_SQRT3: f32 = 0.866_025_4;
                if y.abs() > EQUAL_EARTH_MAX_Y + 1e-4 {
                    return None;
                }
                let y_raw = y / EQUAL_EARTH_NORM;
                let mut theta = (y_raw / A1).clamp(-1.05, 1.05);
                for _ in 0..8 {
                    let t2 = theta * theta;
                    let t6 = t2 * t2 * t2;
                    let t8 = t6 * t2;
                    let f = theta * (A1 + A2 * t2 + A3 * t6 + A4 * t8) - y_raw;
                    let df = A1 + 3.0 * A2 * t2 + 7.0 * A3 * t6 + 9.0 * A4 * t8;
                    if df.abs() < 1e-6 {
                        break;
                    }
                    theta = (theta - f / df).clamp(-1.06, 1.06);
                }
                let sin_lat = theta.sin() / HALF_SQRT3;
                if sin_lat.abs() > 1.0 + 1e-3 {
                    return None;
                }
                let t2 = theta * theta;
                let t6 = t2 * t2 * t2;
                let t8 = t6 * t2;
                let denom = A1 + 3.0 * A2 * t2 + 7.0 * A3 * t6 + 9.0 * A4 * t8;
                let x_scale = EQUAL_EARTH_NORM * (2.0 * SQRT3 * theta.cos()) / (3.0 * denom);
                let max_x = x_scale * PI;
                if x.abs() > max_x + 1e-4 || x_scale < 1e-5 {
                    return None;
                }
                let lon = (x / x_scale).clamp(-PI, PI);
                Some((sin_lat.clamp(-1.0, 1.0).asin(), lon))
            }
            Self::WinkelTripel => {
                if y.abs() > WINKEL_TRIPEL_MAX_Y + 1e-4 || x.abs() > PI + 1e-4 {
                    return None;
                }
                let mut lat = (y / WINKEL_TRIPEL_MAX_Y * FRAC_PI_2).clamp(-FRAC_PI_2, FRAC_PI_2);
                let mut lon = x.clamp(-PI, PI);
                let eps = 1e-4_f32;
                for _ in 0..10 {
                    let cur = Self::WinkelTripel.forward(lat, lon);
                    let rx = cur.x - x;
                    let ry = cur.y - y;
                    if rx * rx + ry * ry < 1e-10 {
                        break;
                    }
                    let d_lat = Self::WinkelTripel.forward((lat + eps).min(FRAC_PI_2), lon) - cur;
                    let d_lon = Self::WinkelTripel.forward(lat, (lon + eps).min(PI)) - cur;
                    let j00 = d_lat.x / eps;
                    let j01 = d_lon.x / eps;
                    let j10 = d_lat.y / eps;
                    let j11 = d_lon.y / eps;
                    let det = j00 * j11 - j01 * j10;
                    if det.abs() < 1e-7 {
                        break;
                    }
                    let step_lat = (j11 * rx - j01 * ry) / det;
                    let step_lon = (-j10 * rx + j00 * ry) / det;
                    lat = (lat - step_lat.clamp(-0.5, 0.5)).clamp(-FRAC_PI_2, FRAC_PI_2);
                    lon = (lon - step_lon.clamp(-0.8, 0.8)).clamp(-PI, PI);
                }
                let check = Self::WinkelTripel.forward(lat, lon);
                if check.distance_squared(xy) > 2.5e-3 {
                    return None;
                }
                Some((lat, lon))
            }
        }
    }
}

/// Wraps any longitude angle in radians cleanly into `(-PI, PI]`.
#[inline]
pub fn wrap_longitude(lon_rad: f32) -> f32 {
    let mut a = (lon_rad + PI).rem_euclid(2.0 * PI) - PI;
    if a <= -PI {
        a += 2.0 * PI;
    }
    a
}

/// Rotates a unit-sphere vector around the Y axis by `-meridian_rad` so that
/// `lon = meridian_rad` maps to `lon' = 0` (`+Z`) and `meridian_rad ± PI` maps to `x' = 0, z' < 0`.
#[inline]
fn rotate_lon_to_map_frame(p: Vec3, cos_cm: f32, sin_cm: f32) -> Vec3 {
    Vec3::new(
        p.x * cos_cm - p.z * sin_cm,
        p.y,
        p.z * cos_cm + p.x * sin_cm,
    )
}

/// Inverse of `rotate_lon_to_map_frame`: rotates a map-frame vector back to true 3D sphere coordinates.
#[inline]
fn rotate_lon_to_world_frame(p: Vec3, cos_cm: f32, sin_cm: f32) -> Vec3 {
    Vec3::new(
        p.x * cos_cm + p.z * sin_cm,
        p.y,
        p.z * cos_cm - p.x * sin_cm,
    )
}

/// Finds the optimal flat-map central meridian (in radians, `(-PI, PI]`) that minimizes land
/// sliced across the left/right map seam while maximizing ocean breathing room on both edges.
///
/// Polar latitudes beyond `±72°` are excluded so circumpolar ice/landmasses cannot bias the cut.
pub fn find_optimal_central_meridian(planet: &PhysicalPlanet, sea_level_offset_m: f32) -> f32 {
    const NUM_BINS: usize = 360;
    const POLAR_CUTOFF_RAD: f32 = 72.0_f32 * PI / 180.0;

    let mut land_bins = [0.0_f32; NUM_BINS];
    let mut total_land = 0.0_f32;

    for (i, &pos) in planet.positions.iter().enumerate() {
        let elev = planet.elevation.get(i).copied().unwrap_or(0.0);
        if elev <= sea_level_offset_m {
            continue;
        }
        let (lat, lon) = vec3_to_lat_lon(pos);
        if lat.abs() > POLAR_CUTOFF_RAD {
            continue;
        }
        // Weight by cos(lat) so equatorial/mid-latitude continental cores count proportionally
        // to their meridian cross-section rather than over-counting high-latitude slivers.
        let weight = lat.cos().max(0.05);
        // Bin `b` corresponds to integer degree `-180 + b` (centered on `[-180, +179]`).
        let deg = lon.to_degrees() + 180.0;
        let b = (deg.round() as isize).rem_euclid(NUM_BINS as isize) as usize;
        land_bins[b] += weight;
        total_land += weight;
    }

    if total_land <= 1e-4 {
        return 0.0;
    }

    // Precompute strictly decreasing full-circle ocean-buffer kernel (`d = 1..=180`) so every
    // ocean gap has a unique minimum at its exact midpoint and wider gaps always beat narrower ones.
    const BUFFER_HALF: usize = NUM_BINS / 2;
    let mut kernel = [0.0_f32; BUFFER_HALF + 1];
    for (d, k) in kernel.iter_mut().enumerate().skip(1) {
        let t = 1.0 - (d as f32 / (BUFFER_HALF as f32 + 1.0));
        // Blend sharp coastal margin repulsion with gentle full-circle centering.
        let near = (-(d as f32 / 18.0).powi(2)).exp();
        *k = near + 0.35 * t * t * t;
    }

    let mut best_cut_bin = 0usize;
    let mut best_score = f32::INFINITY;

    for c in 0..NUM_BINS {
        let prev = (c + NUM_BINS - 1) % NUM_BINS;
        let next = (c + 1) % NUM_BINS;
        // Primary objective: minimize land directly sliced at the seam (with immediate ±1° shoulder).
        let direct_cut = land_bins[c] + 0.35 * (land_bins[prev] + land_bins[next]);

        // Secondary objective: among clean (or equally thin) cuts, prefer the exact midpoint of
        // the widest continuous ocean gap so landmasses sit centered with maximum edge margin.
        let mut buffer_penalty = 0.0_f32;
        for (d, &w) in kernel.iter().enumerate().skip(1) {
            let left = (c + NUM_BINS - d) % NUM_BINS;
            let right = (c + d) % NUM_BINS;
            if d == BUFFER_HALF {
                // Opposite meridian `c + 180` is counted once rather than twice.
                buffer_penalty += land_bins[right] * w;
            } else {
                buffer_penalty += (land_bins[left] + land_bins[right]) * w;
            }
        }

        let score = direct_cut * 1000.0 + buffer_penalty;
        if score < best_score {
            best_score = score;
            best_cut_bin = c;
        }
    }

    let cut_deg = best_cut_bin as f32 - 180.0;
    let central_rad = wrap_longitude((cut_deg + 180.0).to_radians());
    // Snap tiny noise near 0° cleanly to 0.0.
    if central_rad.abs() < 1e-4 {
        0.0
    } else {
        central_rad
    }
}

/// Evaluates `(PLEN, PDFE)` from the 5° Robinson table using piecewise linear interpolation.
/// Identical math is mirrored in `planet.wgsl` so CPU raycast picking matches GPU pixels exactly.
pub fn robinson_table_eval(abs_lat_rad: f32) -> (f32, f32) {
    let lat_deg = abs_lat_rad.to_degrees().clamp(0.0, 90.0);
    let scaled = lat_deg / 5.0;
    let idx = (scaled.floor() as usize).min(17);
    let frac = (scaled - idx as f32).clamp(0.0, 1.0);
    let plen = ROBINSON_PLEN[idx] + (ROBINSON_PLEN[idx + 1] - ROBINSON_PLEN[idx]) * frac;
    let pdfe = ROBINSON_PDFE[idx] + (ROBINSON_PDFE[idx + 1] - ROBINSON_PDFE[idx]) * frac;
    (plen, pdfe)
}

/// Exact inverse of `robinson_table_eval`'s strictly monotonic `PDFE` curve.
fn robinson_inverse_pdfe(pdfe_target: f32) -> f32 {
    for idx in 0..18 {
        let p0 = ROBINSON_PDFE[idx];
        let p1 = ROBINSON_PDFE[idx + 1];
        if pdfe_target <= p1 || idx == 17 {
            let t = ((pdfe_target - p0) / (p1 - p0).max(1e-6)).clamp(0.0, 1.0);
            let lat_deg = (idx as f32 + t) * 5.0;
            return lat_deg.to_radians();
        }
    }
    FRAC_PI_2
}

/// Solves Mollweide's auxiliary angle equation `2*theta + sin(2*theta) = PI * sin(lat)`
/// using Newton-Raphson iteration (converges to `f32` precision in <= 8 iterations).
pub fn solve_mollweide_theta(lat_rad: f32) -> f32 {
    if lat_rad.abs() >= FRAC_PI_2 - 1e-5 {
        return lat_rad.signum() * FRAC_PI_2;
    }
    let rhs = PI * lat_rad.sin();
    let mut theta = lat_rad;
    for _ in 0..8 {
        let two_t = 2.0 * theta;
        let f = two_t + two_t.sin() - rhs;
        let df = 2.0 + 2.0 * two_t.cos();
        if df.abs() < 1e-6 {
            break;
        }
        let step = f / df;
        theta = (theta - step).clamp(-FRAC_PI_2, FRAC_PI_2);
        if step.abs() < 1e-6 {
            break;
        }
    }
    theta
}

/// A single vertex in the antimeridian-split, pole-safe GPU render mesh.
#[derive(Debug, Clone, Copy)]
pub struct SeamSplitVertex {
    /// Unit-sphere 3D position `(x, y, z)` (identical across antimeridian duplicates so
    /// 3D Globe rendering is completely seamless and watertight).
    pub position: Vec3,
    /// Unwrapped `(lat_rad, lon_rad)` strictly within `[-PI/2, PI/2] x [-PI, PI]` with
    /// no antimeridian wrap discontinuity inside any triangle.
    pub lat_rad: f32,
    pub lon_rad: f32,
    /// Surface elevation in meters.
    pub elevation: f32,
    /// Smooth local East/North elevation gradients (meters per radian) for multi-directional hillshade.
    pub slope_e: f32,
    pub slope_n: f32,
    /// Normalized plate hue seed (`0.0..1.0`) for Scientific Plate visualization.
    pub plate_color: f32,
    /// `1.0` on tectonic plate boundary cells, `0.0` in plate interiors.
    pub plate_boundary: f32,
    /// Annual precipitation in mm/yr (`climate.rs`).
    pub rainfall_mm: f32,
    /// Mean annual temperature in Celsius (`climate.rs`).
    pub temperature_c: f32,
    /// Köppen-Geiger biome ID (`0..=15` as f32).
    pub biome_id: f32,
    /// Coastal / ocean gyre thermal anomaly in Celsius (`-6..+6`).
    pub current_anomaly_c: f32,
    /// Lake water depth in meters (`0.0` on dry land and connected ocean, `> 0.0` inside lakes/inland seas).
    pub lake_depth_m: f32,
    /// `1.0` on erosion-locked user cells (`overrides.rs`), `0.0` otherwise.
    pub is_locked: f32,
    /// Zonal (East-West) prevailing wind component (`-1..+1`).
    pub wind_zonal: f32,
    /// Meridional (North-South) prevailing wind component (`-1..+1`).
    pub wind_meridional: f32,
    /// Geomorphology & watershed metadata:
    /// `[saline_or_playa (-1..+1), wetland_or_reef (0..1), basin_hue (0..1 or -1 sea), is_divide (0/1)]`.
    pub geo_meta: [f32; 4],
}

/// Render-ready mesh derived from `PhysicalPlanet` with:
/// - Polar triangles subdivided at exact poles `(0, ±1, 0)` and expanded into pole trapezoids
///   so cylindrical/pseudocylindrical flat projections have zero top/bottom notches or glitches.
/// - Antimeridian-crossing triangles geometrically split along the exact `x = 0, z < 0` half-plane
///   with duplicated seam vertices at `lon = +PI` (East side) and `lon = -PI` (West side),
///   guaranteeing zero stretched polygons across the viewport in flat and morphed views.
#[derive(Debug, Clone)]
pub struct SeamSplitMesh {
    pub vertices: Vec<SeamSplitVertex>,
    pub indices: Vec<u32>,
}

/// Internal vertex representation while splitting a triangle.
#[derive(Debug, Clone, Copy)]
struct TriVert {
    pos: Vec3,
    elev: f32,
    slope_e: f32,
    slope_n: f32,
    plate_color: f32,
    plate_boundary: f32,
    rainfall_mm: f32,
    temperature_c: f32,
    biome_id: f32,
    current_anomaly_c: f32,
    lake_depth_m: f32,
    is_locked: f32,
    wind_zonal: f32,
    wind_meridional: f32,
    geo_meta: [f32; 4],
}

impl SeamSplitMesh {
    /// Builds a tear-free, pole-safe render mesh from a `PhysicalPlanet` using default metadata (`0°` meridian).
    pub fn from_planet(planet: &PhysicalPlanet) -> Self {
        Self::from_planet_full_with_meridian(planet, &HashMap::new(), &[], &[], &[], 0.0, 0.0)
    }

    /// Builds a tear-free, pole-safe render mesh from a `PhysicalPlanet` centered on `central_meridian_rad`.
    pub fn from_planet_with_meridian(planet: &PhysicalPlanet, central_meridian_rad: f32) -> Self {
        Self::from_planet_full_with_meridian(
            planet,
            &HashMap::new(),
            &[],
            &[],
            &[],
            0.0,
            central_meridian_rad,
        )
    }

    /// Builds a tear-free, pole-safe render mesh from a complete `World` centered on `0°`.
    pub fn from_world(world: &World) -> Self {
        Self::from_world_with_meridian(world, 0.0)
    }

    /// Builds a tear-free, pole-safe render mesh from a complete `World` centered on `central_meridian_rad`,
    /// including smooth hillshade slopes, plate metadata, climate, biomes, lakes, geomorphology, and watersheds.
    pub fn from_world_with_meridian(world: &World, central_meridian_rad: f32) -> Self {
        let plate_colors = world.tectonics.plate_color_lookup();
        let n = world.physical.positions.len();
        let sea_level = world.hydrology_config.sea_level_offset_m;
        let geo_meta: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let kind = world
                    .hydrology
                    .lake_kind
                    .get(i)
                    .copied()
                    .unwrap_or_default();
                let sal = world.hydrology.lake_salinity.get(i).copied().unwrap_or(0.0);
                let saline_or_playa = match kind {
                    crate::hydrology::LakeKind::Playa => -sal.max(0.35),
                    crate::hydrology::LakeKind::Saline => sal.max(0.20),
                    _ => 0.0,
                };
                let wetland_or_reef = if world.physical.elevation[i] > sea_level {
                    let w = world.hydrology.wetland_factor.get(i).copied().unwrap_or(0.0);
                    let a = world.hydrology.alluvial_factor.get(i).copied().unwrap_or(0.0);
                    w.max(a * 0.55)
                } else {
                    world.hydrology.reef_factor.get(i).copied().unwrap_or(0.0)
                };
                let bid = world.hydrology.basin_id.get(i).copied().unwrap_or(0);
                let basin_hue = if bid == 0 {
                    -1.0
                } else {
                    ((bid as f32) * 0.618_034 + 0.13).fract()
                };
                let is_divide = if world.hydrology.is_divide.get(i).copied().unwrap_or(false) {
                    1.0
                } else {
                    0.0
                };
                [saline_or_playa, wetland_or_reef, basin_hue, is_divide]
            })
            .collect();
        Self::from_planet_full_with_meridian_and_geo(
            &world.physical,
            &plate_colors,
            &world.climate_diag.current_anomaly_c,
            &world.hydrology.lake_shore_sdf,
            &world.overrides.locked_cells,
            &geo_meta,
            sea_level,
            central_meridian_rad,
        )
    }

    /// Builds a tear-free, pole-safe render mesh centered on `0°` with full metadata.
    pub fn from_planet_full(
        planet: &PhysicalPlanet,
        plate_colors: &HashMap<u16, f32>,
        current_anomaly_c: &[f32],
        lake_depth_m: &[f32],
        locked_cells: &[bool],
        sea_level_offset_m: f32,
    ) -> Self {
        Self::from_planet_full_with_meridian(
            planet,
            plate_colors,
            current_anomaly_c,
            lake_depth_m,
            locked_cells,
            sea_level_offset_m,
            0.0,
        )
    }

    /// Builds a tear-free, pole-safe render mesh with smooth per-vertex hillshade slopes,
    /// complete tectonic/climate/hydrology/override metadata, and seam cut along `central_meridian_rad ± PI`.
    pub fn from_planet_full_with_meridian(
        planet: &PhysicalPlanet,
        plate_colors: &HashMap<u16, f32>,
        current_anomaly_c: &[f32],
        lake_depth_m: &[f32],
        locked_cells: &[bool],
        sea_level_offset_m: f32,
        central_meridian_rad: f32,
    ) -> Self {
        Self::from_planet_full_with_meridian_and_geo(
            planet,
            plate_colors,
            current_anomaly_c,
            lake_depth_m,
            locked_cells,
            &[],
            sea_level_offset_m,
            central_meridian_rad,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_planet_full_with_meridian_and_geo(
        planet: &PhysicalPlanet,
        plate_colors: &HashMap<u16, f32>,
        current_anomaly_c: &[f32],
        lake_depth_m: &[f32],
        locked_cells: &[bool],
        geo_meta: &[[f32; 4]],
        sea_level_offset_m: f32,
        central_meridian_rad: f32,
    ) -> Self {
        let n = planet.positions.len();
        let (sin_cm, cos_cm) = central_meridian_rad.sin_cos();

        // Compute smooth local East/North elevation gradients, plate boundaries, and wind projections.
        let derived: Vec<(f32, f32, f32, f32, f32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let p = planet.positions[i];
                let z0 = planet.elevation[i];
                let pid0 = planet.plate_id[i];
                let east = Vec3::Y.cross(p).normalize_or(Vec3::X);
                let north = p.cross(east).normalize_or(Vec3::Y);

                let mut ge = 0.0_f32;
                let mut we = 0.0_f32;
                let mut gn = 0.0_f32;
                let mut wn = 0.0_f32;
                let mut is_boundary = 0.0_f32;

                for &nbr in &planet.neighbors[i] {
                    if nbr == NO_NEIGHBOR {
                        continue;
                    }
                    let ni = nbr as usize;
                    if planet.plate_id[ni] != pid0 {
                        is_boundary = 1.0;
                    }
                    let dp = planet.positions[ni] - p;
                    let de = dp.dot(east);
                    let dn = dp.dot(north);
                    let dz = planet.elevation[ni] - z0;
                    ge += dz * de;
                    we += de * de;
                    gn += dz * dn;
                    wn += dn * dn;
                }

                let slope_e = if we > 1e-8 { ge / we } else { 0.0 };
                let slope_n = if wn > 1e-8 { gn / wn } else { 0.0 };
                let w = planet.wind.get(i).copied().unwrap_or(Vec3::ZERO);
                let wz = w.dot(east);
                let wm = w.dot(north);
                (slope_e, slope_n, is_boundary, wz, wm)
            })
            .collect();

        let plate_color_for = |pid: u16| -> f32 {
            plate_colors
                .get(&pid)
                .copied()
                .unwrap_or_else(|| ((pid as f32) * 0.618_034).fract())
        };

        let mut vertices: Vec<SeamSplitVertex> = Vec::with_capacity(n + 2048);
        let mut indices: Vec<u32> = Vec::with_capacity(planet.triangles.len() * 3 + 4096);

        // Reuse original vertex indices for the ~98% of vertices that never touch the seam/poles.
        let mut base_index_map: Vec<u32> = vec![u32::MAX; n];

        let make_tri_vert = |idx: u32| -> TriVert {
            let i = idx as usize;
            let (slope_e, slope_n, plate_boundary, wind_zonal, wind_meridional) = derived[i];
            // Only pass positive signed lake waterline depth to the GPU for ABOVE-sea-level
            // highland lakes (negative outside & on below-sea-level inland seas so coastlines
            // contour smoothly at `0.0` with zero stacked double-shorelines).
            let gpu_lake_depth = if planet.elevation[i] > sea_level_offset_m {
                lake_depth_m.get(i).copied().unwrap_or(-500.0)
            } else {
                -500.0
            };
            TriVert {
                // Rotate into map frame so all polar & antimeridian clipping happens against x'=0, z'<0.
                pos: rotate_lon_to_map_frame(planet.positions[i], cos_cm, sin_cm),
                elev: planet.elevation[i],
                slope_e,
                slope_n,
                plate_color: plate_color_for(planet.plate_id[i]),
                plate_boundary,
                rainfall_mm: planet.rainfall.get(i).copied().unwrap_or(0.0),
                temperature_c: planet.temperature.get(i).copied().unwrap_or(0.0),
                biome_id: planet.biome.get(i).copied().unwrap_or(0) as f32,
                current_anomaly_c: current_anomaly_c.get(i).copied().unwrap_or(0.0),
                lake_depth_m: gpu_lake_depth,
                is_locked: if locked_cells.get(i).copied().unwrap_or(false) { 1.0 } else { 0.0 },
                wind_zonal,
                wind_meridional,
                geo_meta: geo_meta.get(i).copied().unwrap_or([0.0, 0.0, -1.0, 0.0]),
            }
        };

        for &[ia, ib, ic] in &planet.triangles {
            let va = make_tri_vert(ia);
            let vb = make_tri_vert(ib);
            let vc = make_tri_vert(ic);

            // Fast path: interior triangle that neither touches a pole nor crosses the antimeridian.
            if !triangle_needs_splitting(va.pos, vb.pos, vc.pos) {
                for (orig_idx, tv) in [(ia, va), (ib, vb), (ic, vc)] {
                    let mapped = base_index_map[orig_idx as usize];
                    let gpu_idx = if mapped != u32::MAX {
                        mapped
                    } else {
                        let (lat_rad, lon_rad) = vec3_to_lat_lon(tv.pos);
                        let new_idx = push_vert(&mut vertices, tv, lat_rad, lon_rad, cos_cm, sin_cm);
                        base_index_map[orig_idx as usize] = new_idx;
                        new_idx
                    };
                    indices.push(gpu_idx);
                }
                continue;
            }

            // Slow path: split polar enclosure first, then clip along the map-frame antimeridian plane x = 0, z < 0.
            let mut polar_tris = [([va, vb, vc]); 3];
            let polar_count = split_enclosing_pole(va, vb, vc, &mut polar_tris);

            for tri in polar_tris.iter().take(polar_count) {
                emit_antimeridian_safe_triangle(
                    tri[0],
                    tri[1],
                    tri[2],
                    cos_cm,
                    sin_cm,
                    &mut vertices,
                    &mut indices,
                );
            }
        }

        Self { vertices, indices }
    }
}

/// Returns true if a triangle is near/enclosing a pole OR touches/crosses the antimeridian (`x = 0, z < 0`).
fn triangle_needs_splitting(a: Vec3, b: Vec3, c: Vec3) -> bool {
    const POLE_EPS: f32 = 0.998; // ~86.4 deg; safely catches all polar cap triangles.
    if a.y.abs() > POLE_EPS || b.y.abs() > POLE_EPS || c.y.abs() > POLE_EPS {
        return true;
    }

    // Any triangle with a vertex in the back hemisphere (`z < 0`) that straddles or lies on `x = 0`
    // can cross the antimeridian.
    let any_back = a.z < 0.05 || b.z < 0.05 || c.z < 0.05;
    if !any_back {
        return false;
    }

    let min_x = a.x.min(b.x).min(c.x);
    let max_x = a.x.max(b.x).max(c.x);
    min_x <= 1e-6 && max_x >= -1e-6
}

/// Checks if a spherical triangle `(a, b, c)` contains `+Y` or `-Y` in its interior
/// and, if so, fans it into 3 sub-triangles meeting at the exact pole.
fn split_enclosing_pole(
    a: TriVert,
    b: TriVert,
    c: TriVert,
    out: &mut [[TriVert; 3]; 3],
) -> usize {
    for pole in [Vec3::Y, Vec3::NEG_Y] {
        // Already has this pole as a vertex?
        if is_pole(a.pos, pole) || is_pole(b.pos, pole) || is_pole(c.pos, pole) {
            out[0] = [a, b, c];
            return 1;
        }
        // Check if `pole` lies inside the outward-CCW spherical triangle (a, b, c).
        let s0 = a.pos.cross(b.pos).dot(pole);
        let s1 = b.pos.cross(c.pos).dot(pole);
        let s2 = c.pos.cross(a.pos).dot(pole);
        if s0 >= -1e-7 && s1 >= -1e-7 && s2 >= -1e-7 {
            let pole_v = TriVert {
                pos: pole,
                elev: (a.elev + b.elev + c.elev) / 3.0,
                slope_e: (a.slope_e + b.slope_e + c.slope_e) / 3.0,
                slope_n: (a.slope_n + b.slope_n + c.slope_n) / 3.0,
                plate_color: a.plate_color,
                plate_boundary: (a.plate_boundary + b.plate_boundary + c.plate_boundary) / 3.0,
                rainfall_mm: (a.rainfall_mm + b.rainfall_mm + c.rainfall_mm) / 3.0,
                temperature_c: (a.temperature_c + b.temperature_c + c.temperature_c) / 3.0,
                biome_id: a.biome_id,
                current_anomaly_c: (a.current_anomaly_c + b.current_anomaly_c + c.current_anomaly_c) / 3.0,
                lake_depth_m: (a.lake_depth_m + b.lake_depth_m + c.lake_depth_m) / 3.0,
                is_locked: (a.is_locked + b.is_locked + c.is_locked) / 3.0,
                wind_zonal: (a.wind_zonal + b.wind_zonal + c.wind_zonal) / 3.0,
                wind_meridional: (a.wind_meridional + b.wind_meridional + c.wind_meridional) / 3.0,
                geo_meta: [
                    (a.geo_meta[0] + b.geo_meta[0] + c.geo_meta[0]) / 3.0,
                    (a.geo_meta[1] + b.geo_meta[1] + c.geo_meta[1]) / 3.0,
                    a.geo_meta[2],
                    (a.geo_meta[3] + b.geo_meta[3] + c.geo_meta[3]) / 3.0,
                ],
            };
            out[0] = [a, b, pole_v];
            out[1] = [b, c, pole_v];
            out[2] = [c, a, pole_v];
            return 3;
        }
    }

    out[0] = [a, b, c];
    1
}

#[inline]
fn is_pole(p: Vec3, pole: Vec3) -> bool {
    p.dot(pole) > 1.0 - 1e-6
}

#[inline]
fn is_any_pole(p: Vec3) -> bool {
    p.y.abs() > 1.0 - 1e-6
}

/// Returns `true` iff the great-circle edge `(p0, p1)` strictly crosses `x = 0` with `z < 0`.
#[inline]
fn edge_crosses_antimeridian(p0: Vec3, p1: Vec3) -> bool {
    if (p0.x > 1e-7 && p1.x < -1e-7) || (p0.x < -1e-7 && p1.x > 1e-7) {
        let t = p0.x / (p0.x - p1.x);
        let z_cross = p0.z + t * (p1.z - p0.z);
        return z_cross < 0.0;
    }
    false
}

/// Clips a triangle against the antimeridian plane (`x = 0` in the `z < 0` hemisphere)
/// and emits clean East (`lon <= +PI`) and West (`lon >= -PI`) triangles,
/// expanding any pole-incident triangle into a zero-notch polar trapezoid.
fn emit_antimeridian_safe_triangle(
    a: TriVert,
    b: TriVert,
    c: TriVert,
    cos_cm: f32,
    sin_cm: f32,
    vertices: &mut Vec<SeamSplitVertex>,
    indices: &mut Vec<u32>,
) {
    // Exact test: does any edge cross the antimeridian half-plane (`x = 0, z < 0`)?
    let crosses_x0 = edge_crosses_antimeridian(a.pos, b.pos)
        || edge_crosses_antimeridian(b.pos, c.pos)
        || edge_crosses_antimeridian(c.pos, a.pos);

    if !crosses_x0 {
        // Decide whether boundary vertices lying on `x = 0, z < 0` belong to East (+PI) or West (-PI).
        let side_east = (a.pos.x + b.pos.x + c.pos.x) >= 0.0;
        emit_single_side_triangle(a, b, c, side_east, cos_cm, sin_cm, vertices, indices);
        return;
    }

    // Sutherland-Hodgman polygon clip against the half-spaces `x >= 0` (East) and `x <= 0` (West).
    let poly = [a, b, c];
    let east_poly = clip_triangle_halfspace(&poly, true);
    let west_poly = clip_triangle_halfspace(&poly, false);

    for (clipped, side_east) in [(east_poly, true), (west_poly, false)] {
        if clipped.len() >= 3 {
            // Convex polygon fan: (v0, v_k, v_{k+1}) preserves outward CCW winding.
            for k in 1..(clipped.len() - 1) {
                emit_single_side_triangle(
                    clipped[0],
                    clipped[k],
                    clipped[k + 1],
                    side_east,
                    cos_cm,
                    sin_cm,
                    vertices,
                    indices,
                );
            }
        }
    }
}

/// Clips a 3-vertex triangle against `x >= 0` (`keep_east = true`) or `x <= 0` (`keep_east = false`),
/// returning 0, 3, or 4 vertices in CCW order.
fn clip_triangle_halfspace(tri: &[TriVert; 3], keep_east: bool) -> Vec<TriVert> {
    let mut out = Vec::with_capacity(4);
    let sign = if keep_east { 1.0 } else { -1.0 };

    for i in 0..3 {
        let curr = tri[i];
        let next = tri[(i + 1) % 3];
        let d_curr = curr.pos.x * sign;
        let d_next = next.pos.x * sign;
        let in_curr = d_curr >= -1e-7;
        let in_next = d_next >= -1e-7;

        if in_curr {
            out.push(curr);
        }
        if in_curr != in_next {
            let denom = d_curr - d_next;
            let t = if denom.abs() > 1e-8 {
                (d_curr / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let mut pos = curr.pos.lerp(next.pos, t);
            // Snap cleanly onto the exact x = 0 meridian plane before normalizing.
            pos.x = 0.0;
            pos = pos.normalize();
            let elev = curr.elev + (next.elev - curr.elev) * t;
            let slope_e = curr.slope_e + (next.slope_e - curr.slope_e) * t;
            let slope_n = curr.slope_n + (next.slope_n - curr.slope_n) * t;
            let plate_color = if t < 0.5 { curr.plate_color } else { next.plate_color };
            let plate_boundary = curr.plate_boundary + (next.plate_boundary - curr.plate_boundary) * t;
            let rainfall_mm = curr.rainfall_mm + (next.rainfall_mm - curr.rainfall_mm) * t;
            let temperature_c = curr.temperature_c + (next.temperature_c - curr.temperature_c) * t;
            let biome_id = if t < 0.5 { curr.biome_id } else { next.biome_id };
            let current_anomaly_c =
                curr.current_anomaly_c + (next.current_anomaly_c - curr.current_anomaly_c) * t;
            let lake_depth_m = curr.lake_depth_m + (next.lake_depth_m - curr.lake_depth_m) * t;
            let is_locked = curr.is_locked + (next.is_locked - curr.is_locked) * t;
            let wind_zonal = curr.wind_zonal + (next.wind_zonal - curr.wind_zonal) * t;
            let wind_meridional = curr.wind_meridional + (next.wind_meridional - curr.wind_meridional) * t;
            let geo_meta = [
                curr.geo_meta[0] + (next.geo_meta[0] - curr.geo_meta[0]) * t,
                curr.geo_meta[1] + (next.geo_meta[1] - curr.geo_meta[1]) * t,
                if t < 0.5 { curr.geo_meta[2] } else { next.geo_meta[2] },
                curr.geo_meta[3] + (next.geo_meta[3] - curr.geo_meta[3]) * t,
            ];
            out.push(TriVert {
                pos,
                elev,
                slope_e,
                slope_n,
                plate_color,
                plate_boundary,
                rainfall_mm,
                temperature_c,
                biome_id,
                current_anomaly_c,
                lake_depth_m,
                is_locked,
                wind_zonal,
                wind_meridional,
                geo_meta,
            });
        }
    }

    // Deduplicate consecutive identical vertices (can happen when a vertex sits right on x = 0).
    let mut deduped: Vec<TriVert> = Vec::with_capacity(out.len());
    for v in out {
        if deduped
            .last()
            .is_none_or(|prev| prev.pos.distance_squared(v.pos) > 1e-10)
        {
            deduped.push(v);
        }
    }
    if deduped.len() > 1 && deduped.first().unwrap().pos.distance_squared(deduped.last().unwrap().pos) <= 1e-10 {
        deduped.pop();
    }

    deduped
}

/// Emits a triangle that lies strictly on one side of the antimeridian (`side_east` = true -> East).
/// If one of the 3 vertices is a pole (`±Y`), expands it into a 2-triangle polar trapezoid
/// so cylindrical and pseudocylindrical flat projections have zero top/bottom gaps.
fn emit_single_side_triangle(
    a: TriVert,
    b: TriVert,
    c: TriVert,
    side_east: bool,
    cos_cm: f32,
    sin_cm: f32,
    vertices: &mut Vec<SeamSplitVertex>,
    indices: &mut Vec<u32>,
) {
    // Rotate vertices so if any vertex is a pole, it is in slot `p` (preserving CCW order `(u, v, p)`).
    let pole_rotated = if is_any_pole(a.pos) {
        Some((b, c, a))
    } else if is_any_pole(b.pos) {
        Some((c, a, b))
    } else if is_any_pole(c.pos) {
        Some((a, b, c))
    } else {
        None
    };

    if let Some((u, v, p)) = pole_rotated {
        if is_any_pole(u.pos) || is_any_pole(v.pos) {
            return; // Degenerate zero-area sliver at pole.
        }
        let (lat_u, lon_u) = lat_lon_on_side(u.pos, side_east);
        let (lat_v, lon_v) = lat_lon_on_side(v.pos, side_east);
        let lat_p = if p.pos.y >= 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };

        // Emit polar trapezoid `(u, v, p_v, p_u)` as two CCW triangles `(u, v, p_v)` and `(u, p_v, p_u)`.
        // In 3D Globe mode `p_u.position == p_v.position == (0, ±1, 0)`, so `(u, p_v, p_u)` has zero area
        // and `(u, v, p_v)` is the exact original spherical triangle!
        let iu = push_vert(vertices, u, lat_u, lon_u, cos_cm, sin_cm);
        let iv = push_vert(vertices, v, lat_v, lon_v, cos_cm, sin_cm);
        let ipv = push_vert(vertices, p, lat_p, lon_v, cos_cm, sin_cm);
        let ipu = push_vert(vertices, p, lat_p, lon_u, cos_cm, sin_cm);

        indices.extend_from_slice(&[iu, iv, ipv, iu, ipv, ipu]);
        return;
    }

    let (lat_a, lon_a) = lat_lon_on_side(a.pos, side_east);
    let (lat_b, lon_b) = lat_lon_on_side(b.pos, side_east);
    let (lat_c, lon_c) = lat_lon_on_side(c.pos, side_east);

    let ia = push_vert(vertices, a, lat_a, lon_a, cos_cm, sin_cm);
    let ib = push_vert(vertices, b, lat_b, lon_b, cos_cm, sin_cm);
    let ic = push_vert(vertices, c, lat_c, lon_c, cos_cm, sin_cm);
    indices.extend_from_slice(&[ia, ib, ic]);
}

#[inline]
fn lat_lon_on_side(pos: Vec3, side_east: bool) -> (f32, f32) {
    let (lat, mut lon) = vec3_to_lat_lon(pos);
    // Vertices sitting directly on the antimeridian (`x == 0, z < 0`) get `+PI` on the East half
    // and `-PI` on the West half so both edges meet cleanly without wrapping.
    if pos.x.abs() < 1e-5 && pos.z < 0.0 {
        lon = if side_east { PI } else { -PI };
    }
    (lat, lon)
}

#[inline]
fn push_vert(
    vertices: &mut Vec<SeamSplitVertex>,
    tv: TriVert,
    lat_rad: f32,
    lon_rad: f32,
    cos_cm: f32,
    sin_cm: f32,
) -> u32 {
    let idx = vertices.len() as u32;
    vertices.push(SeamSplitVertex {
        // Un-rotate back to true 3D sphere coordinates so 3D Globe & Auto morph stay exact.
        position: rotate_lon_to_world_frame(tv.pos, cos_cm, sin_cm),
        lat_rad,
        lon_rad,
        elevation: tv.elev,
        slope_e: tv.slope_e,
        slope_n: tv.slope_n,
        plate_color: tv.plate_color,
        plate_boundary: tv.plate_boundary,
        rainfall_mm: tv.rainfall_mm,
        temperature_c: tv.temperature_c,
        biome_id: tv.biome_id,
        current_anomaly_c: tv.current_anomaly_c,
        lake_depth_m: tv.lake_depth_m,
        is_locked: tv.is_locked,
        wind_zonal: tv.wind_zonal,
        wind_meridional: tv.wind_meridional,
        geo_meta: tv.geo_meta,
    });
    idx
}

/// Computes the unit-sphere position for a latitude/longitude pair (re-exported convenience).
#[inline]
pub fn unproject_to_sphere(projection: FlatProjection, xy: Vec2) -> Option<Vec3> {
    let (lat, lon) = projection.inverse(xy)?;
    Some(lat_lon_to_vec3(lat, lon))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    #[test]
    fn mercator_projection_round_trips() {
        let samples_deg = [
            (0.0_f32, 0.0_f32),
            (37.7749, -122.4194),
            (-33.8688, 151.2093),
            (51.5074, -0.1278),
            (70.0, 179.9),
            (-70.0, -179.9),
            (85.0, 45.0),
            (-85.0, -135.0),
        ];

        for (lat_deg, lon_deg) in samples_deg {
            let lat = lat_deg.to_radians();
            let lon = lon_deg.to_radians();
            let xy = FlatProjection::WebMercator.forward(lat, lon);
            let (lat2, lon2) = FlatProjection::WebMercator
                .inverse(xy)
                .expect("Mercator inverse should succeed for valid coordinates");
            assert!(
                (lat - lat2).abs() < 1e-5,
                "Mercator lat mismatch for ({lat_deg}, {lon_deg}): {} vs {}",
                lat.to_degrees(),
                lat2.to_degrees()
            );
            assert!(
                (lon - lon2).abs() < 1e-5,
                "Mercator lon mismatch for ({lat_deg}, {lon_deg}): {} vs {}",
                lon.to_degrees(),
                lon2.to_degrees()
            );
        }

        // Points outside the Mercator square [-PI, PI]^2 must return None.
        assert!(FlatProjection::WebMercator.inverse(Vec2::new(PI + 0.5, 0.0)).is_none());
        assert!(FlatProjection::WebMercator.inverse(Vec2::new(0.0, PI + 0.5)).is_none());
    }

    #[test]
    fn all_four_projections_round_trip() {
        let samples_deg = [
            (0.0_f32, 0.0_f32),
            (23.5, 114.2),
            (-41.3, -72.8),
            (64.1, -21.9),
            (-78.0, 166.7),
            (84.0, -179.0),
        ];

        for proj in FlatProjection::ALL {
            for (lat_deg, lon_deg) in samples_deg {
                let lat = lat_deg.to_radians();
                let lon = lon_deg.to_radians();
                let xy = proj.forward(lat, lon);
                let (lat2, lon2) = proj
                    .inverse(xy)
                    .unwrap_or_else(|| panic!("{proj:?} inverse failed at ({lat_deg}, {lon_deg})"));
                assert!(
                    (lat - lat2).abs() < 1e-4,
                    "{proj:?} lat mismatch: {} vs {}",
                    lat.to_degrees(),
                    lat2.to_degrees()
                );
                assert!(
                    (lon - lon2).abs() < 1e-4,
                    "{proj:?} lon mismatch: {} vs {}",
                    lon.to_degrees(),
                    lon2.to_degrees()
                );
            }
        }

        // Verify Mollweide rejects corner outside its 2:1 ellipse.
        assert!(FlatProjection::Mollweide.inverse(Vec2::new(PI * 0.95, FRAC_PI_2 * 0.95)).is_none());
        // Verify Robinson rejects corner outside its tapered pole width.
        assert!(FlatProjection::Robinson.inverse(Vec2::new(PI * 0.9, ROBINSON_Y_SCALE * 0.95)).is_none());
    }

    #[test]
    fn seam_split_mesh_has_no_antimeridian_tearing_or_polar_glitches() {
        // Test at full Level-6 live resolution (40,962 vertices -> 81,920+ triangles).
        let world = World::new(42);
        let mesh = SeamSplitMesh::from_planet(&world.physical);

        assert_eq!(mesh.indices.len() % 3, 0);
        assert!(mesh.indices.len() > world.physical.triangles.len() * 3);

        for tri in mesh.indices.chunks_exact(3) {
            let a = mesh.vertices[tri[0] as usize];
            let b = mesh.vertices[tri[1] as usize];
            let c = mesh.vertices[tri[2] as usize];

            // 1. All coordinates must be finite and within [-PI/2, PI/2] x [-PI, PI].
            for v in [a, b, c] {
                assert!(v.lat_rad.is_finite() && v.lon_rad.is_finite());
                assert!(v.lat_rad.abs() <= FRAC_PI_2 + 1e-5);
                assert!(v.lon_rad.abs() <= PI + 1e-5);
                assert!((v.position.length() - 1.0).abs() < 1e-4);
            }

            // 2. Zero antimeridian tearing: no triangle may span >= 180 degrees of longitude.
            let min_lon = a.lon_rad.min(b.lon_rad).min(c.lon_rad);
            let max_lon = a.lon_rad.max(b.lon_rad).max(c.lon_rad);
            assert!(
                (max_lon - min_lon) < PI - 1e-3,
                "Antimeridian tearing detected: lon span {:.2} deg (lons: {:.1}, {:.1}, {:.1})",
                (max_lon - min_lon).to_degrees(),
                a.lon_rad.to_degrees(),
                b.lon_rad.to_degrees(),
                c.lon_rad.to_degrees(),
            );

            // 3. Outward CCW winding preserved across all 4 flat projections.
            for proj in FlatProjection::ALL {
                let pa = proj.forward(a.lat_rad, a.lon_rad);
                let pb = proj.forward(b.lat_rad, b.lon_rad);
                let pc = proj.forward(c.lat_rad, c.lon_rad);
                assert!(pa.is_finite() && pb.is_finite() && pc.is_finite());
                let area2d = (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x);
                assert!(
                    area2d >= -1e-4,
                    "Inverted 2D winding in {proj:?} (area={area2d}) for lats ({:.1}, {:.1}, {:.1})",
                    a.lat_rad.to_degrees(),
                    b.lat_rad.to_degrees(),
                    c.lat_rad.to_degrees(),
                );
            }
        }
    }

    #[test]
    fn seam_split_mesh_with_shifted_meridian_is_tear_free_and_preserves_3d_positions() {
        let world = World::new(7);
        for deg in [-135.0_f32, -42.0, 73.5, 180.0] {
            let cm = deg.to_radians();
            let mesh = SeamSplitMesh::from_planet_with_meridian(&world.physical, cm);
            assert_eq!(mesh.indices.len() % 3, 0);
            for tri in mesh.indices.chunks_exact(3) {
                let a = mesh.vertices[tri[0] as usize];
                let b = mesh.vertices[tri[1] as usize];
                let c = mesh.vertices[tri[2] as usize];
                let min_lon = a.lon_rad.min(b.lon_rad).min(c.lon_rad);
                let max_lon = a.lon_rad.max(b.lon_rad).max(c.lon_rad);
                assert!(
                    (max_lon - min_lon) < PI - 1e-3,
                    "Meridian {deg}° seam tearing: lon span {:.2}°",
                    (max_lon - min_lon).to_degrees()
                );
                // Check that un-rotated 3D position agrees with (lat, wrap(lon_map + cm)) for non-poles.
                for v in [a, b, c] {
                    if v.position.y.abs() < 0.999 {
                        let (lat_true, lon_true) = vec3_to_lat_lon(v.position);
                        let expected_lon = wrap_longitude(v.lon_rad + cm);
                        let diff = wrap_longitude(lon_true - expected_lon).abs();
                        assert!(
                            (lat_true - v.lat_rad).abs() < 1e-4 && diff < 1e-4,
                            "3D/2D mismatch at meridian {deg}°: lat diff {}, lon diff {}",
                            (lat_true - v.lat_rad).abs(),
                            diff
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn optimal_central_meridian_centers_antimeridian_continent() {
        let mut planet = PhysicalPlanet::new(4, 1);
        // Place a single synthetic continent straddling ±180° (lon in [150°, 180°] U [-180°, -150°]).
        for (i, &pos) in planet.positions.iter().enumerate() {
            let (lat, lon) = vec3_to_lat_lon(pos);
            let is_land = lat.abs() < 40.0_f32.to_radians() && lon.abs() > 150.0_f32.to_radians();
            planet.elevation[i] = if is_land { 1200.0 } else { -3000.0 };
        }
        let cm = find_optimal_central_meridian(&planet, 0.0);
        // Optimal central meridian should be near ±180° (so cut is near 0° in open ocean).
        let dist_from_180 = wrap_longitude(cm - PI).abs().to_degrees();
        assert!(
            dist_from_180 < 5.0,
            "Expected central meridian near ±180°, got {:.1}°",
            cm.to_degrees()
        );
    }

    #[test]
    fn equal_earth_and_winkel_tripel_round_trip_accurately() {
        for proj in [FlatProjection::EqualEarth, FlatProjection::WinkelTripel] {
            for lat_deg in [-80, -45, -15, 0, 20, 55, 80] {
                for lon_deg in [-170, -100, -30, 0, 45, 120, 170] {
                    let lat = (lat_deg as f32).to_radians();
                    let lon = (lon_deg as f32).to_radians();
                    let xy = proj.forward(lat, lon);
                    let (lat2, lon2) = proj
                        .inverse(xy)
                        .unwrap_or_else(|| panic!("{proj:?} inverse failed at ({lat_deg}, {lon_deg})"));
                    assert!(
                        (lat - lat2).abs() < 2e-3 && (lon - lon2).abs() < 2e-3,
                        "{proj:?} round-trip mismatch at ({lat_deg}, {lon_deg}): got ({:.3}, {:.3})",
                        lat2.to_degrees(),
                        lon2.to_degrees()
                    );
                }
            }
        }
    }
}
