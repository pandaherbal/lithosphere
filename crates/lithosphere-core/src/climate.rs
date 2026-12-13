//! Atmospheric circulation, ocean gyres, orographic precipitation & rain shadows,
//! and 15-zone Köppen-Geiger biome classification (ARCHITECTURE.md §4.3).

use crate::sphere::{NO_NEIGHBOR, vec3_to_lat_lon_deg};
use crate::world::PhysicalPlanet;
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Real-Earth Ecological & Köppen-Geiger Biome Classification (16 Land Zones + Ocean `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum KoppenBiome {
    Ocean = 0,
    Af = 1,      // Tropical Rainforest
    Am = 2,      // Tropical Monsoon Forest
    Aw = 3,      // Tropical Savanna
    BWh = 4,     // Hot Desert
    BWk = 5,     // Cold Desert
    BSh = 6,     // Semidesert / Hot Steppe
    BSk = 7,     // Grass Steppe
    Csa = 8,     // Mediterranean Scrub & Forest
    Cfa = 9,     // Humid Subtropical Forest
    Cfb = 10,    // Atlantic / Oceanic Forest
    Dfa = 11,    // Central Mixed Forest
    Dfb = 12,    // Eastern Mixed Forest
    Dfc = 13,    // Boreal Forest (Taiga)
    ET = 14,     // Tundra
    EF = 15,     // Ice Sheet & Glaciers
    Montane = 16, // Montane (Alpine Forest & Meadow)
}

impl KoppenBiome {
    pub const fn from_id(id: u8) -> Self {
        match id {
            1 => Self::Af,
            2 => Self::Am,
            3 => Self::Aw,
            4 => Self::BWh,
            5 => Self::BWk,
            6 => Self::BSh,
            7 => Self::BSk,
            8 => Self::Csa,
            9 => Self::Cfa,
            10 => Self::Cfb,
            11 => Self::Dfa,
            12 => Self::Dfb,
            13 => Self::Dfc,
            14 => Self::ET,
            15 => Self::EF,
            16 => Self::Montane,
            _ => Self::Ocean,
        }
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::Ocean => "Sea",
            Self::Af => "Af",
            Self::Am => "Am",
            Self::Aw => "Aw",
            Self::BWh => "BWh",
            Self::BWk => "BWk",
            Self::BSh => "BSh",
            Self::BSk => "BSk",
            Self::Csa => "Csa",
            Self::Cfa => "Cfa",
            Self::Cfb => "Cfb",
            Self::Dfa => "Dfa",
            Self::Dfb => "Dfb",
            Self::Dfc => "Dfc",
            Self::ET => "ET",
            Self::EF => "EF",
            Self::Montane => "H",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ocean => "Ocean",
            Self::Af => "Tropical Rainforest",
            Self::Am => "Tropical Monsoon",
            Self::Aw => "Savanna",
            Self::BWh => "Hot Desert",
            Self::BWk => "Cold Desert",
            Self::BSh => "Semidesert",
            Self::BSk => "Grass Steppe",
            Self::Csa => "Mediterranean",
            Self::Cfa => "Subtropical Forest",
            Self::Cfb => "Atlantic Forest",
            Self::Dfa => "Central Mixed Forest",
            Self::Dfb => "Eastern Mixed Forest",
            Self::Dfc => "Boreal Forest (Taiga)",
            Self::ET => "Tundra",
            Self::EF => "Ice Sheet",
            Self::Montane => "Montane Forest & Meadow",
        }
    }
}

/// Climate simulation parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClimateConfig {
    /// Global atmospheric moisture multiplier (`0.5 ..= 1.5`, default `1.0`).
    pub moisture_multiplier: f32,
    /// Sea level offset in meters (`-1000.0 ..= +1000.0`, default `0.0`).
    pub sea_level_offset_m: f32,
}

impl Default for ClimateConfig {
    fn default() -> Self {
        Self {
            moisture_multiplier: 1.0,
            sea_level_offset_m: 0.0,
        }
    }
}

/// Auxiliary climate diagnostics (ocean current vectors & thermal anomaly for visualization & telemetry).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClimateDiagnostics {
    /// Signed ocean/coastal current temperature anomaly in Celsius (`-6.0` cold .. `+6.0` warm).
    pub current_anomaly_c: Vec<f32>,
    /// Tangent surface ocean current velocity vectors on the unit sphere (`Vec3::ZERO` on land).
    #[serde(default)]
    pub ocean_current: Vec<Vec3>,
}

/// Runs the full atmospheric wind, ocean gyre, temperature, orographic rainfall, and
/// Köppen-Geiger biome pipeline onto `planet`.
pub fn simulate_climate(
    planet: &mut PhysicalPlanet,
    config: ClimateConfig,
) -> ClimateDiagnostics {
    simulate_climate_with_lakes(planet, config, &[])
}

/// Runs the full climate pipeline with optional Pass-1 inland lake evaporation weights
/// (`0.0` on dry land/ocean, `0.16..1.0` on inland lakes scaled by basin size).
pub fn simulate_climate_with_lakes(
    planet: &mut PhysicalPlanet,
    config: ClimateConfig,
    lake_weights: &[f32],
) -> ClimateDiagnostics {
    let n = planet.positions.len();
    let sea_level = config.sea_level_offset_m;
    let is_land: Vec<bool> = planet.elevation.iter().map(|&z| z > sea_level).collect();

    // Scale hop-based diffusion & advection counts cleanly for mesh level (L6=1x, L7=2x, L8=4x, L9=8x)
    // so pressure systems, currents, and moisture span the exact same real-world km at every level!
    let level_steps: usize = 1usize << (planet.level.saturating_sub(6).min(3) as usize);

    // ------------------------------------------------------------------------
    // 1. Geography-Driven Atmospheric Pressure, Coriolis Geostrophic Winds &
    //    Mountain Blocking/Deflection (drives both moisture advection & animated wind streams!)
    // ------------------------------------------------------------------------
    // Compute a smooth land-fraction field (diffused `is_land`) to locate continental thermal
    // interiors vs. open subtropical oceanic gyre basins.
    let mut land_smooth: Vec<f32> = is_land.iter().map(|&l| if l { 1.0 } else { 0.0 }).collect();
    let land_smooth_passes = (10 * level_steps).min(36);
    for _ in 0..land_smooth_passes {
        let prev = land_smooth.clone();
        land_smooth
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                let mut sum = prev[i] * 2.0;
                let mut wsum = 2.0_f32;
                for &nbr in &planet.neighbors[i] {
                    if nbr != NO_NEIGHBOR {
                        sum += prev[nbr as usize];
                        wsum += 1.0;
                    }
                }
                *out = sum / wsum;
            });
    }

    // Deterministic world-dependent synoptic storm-track eddies & oceanic gyre centers
    // (derived from continental elevation fingerprint so every planet has unique, natural swirls).
    let mut world_hash: u64 = 0x517C_C1B7_2722_0A95;
    for idx in (0..n).step_by((n / 64).max(1)) {
        world_hash ^= (planet.elevation[idx].to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        world_hash = world_hash.rotate_left(13).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    let mut vortices: Vec<(Vec3, f32, f32)> = Vec::with_capacity(14);
    for k in 0..14u64 {
        let h1 = splitmix64_climate(world_hash ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let h2 = splitmix64_climate(h1 ^ 0x94D0_49BB_1331_11EB);
        let h3 = splitmix64_climate(h2 ^ 0xBF58_476D_1CE4_E5B9);
        let u1 = (h1 >> 40) as f32 / ((1u32 << 24) as f32);
        let u2 = (h2 >> 40) as f32 / ((1u32 << 24) as f32);
        let u3 = (h3 >> 40) as f32 / ((1u32 << 24) as f32);

        let lon = (u1 * 2.0 - 1.0) * std::f32::consts::PI;
        let hemi = if k % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let (lat_deg, strength, radius_rad) = if k < 8 {
            // Mid/high-latitude baroclinic storm-track cyclones (42°..64°).
            (hemi * (42.0 + u2 * 22.0), -(7.0 + u3 * 7.5), 0.22 + u3 * 0.14)
        } else if k < 12 {
            // Subtropical oceanic anticyclone high-pressure cells (22°..36°).
            (hemi * (22.0 + u2 * 14.0), 6.0 + u3 * 5.0, 0.34 + u3 * 0.14)
        } else {
            // Compact intense tropical ocean cyclone core (12°..24°, ocean-weighted below).
            (hemi * (12.0 + u2 * 12.0), -(11.0 + u3 * 6.0), 0.12 + u3 * 0.05)
        };
        let lat = lat_deg.to_radians();
        let pos = Vec3::new(lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()).normalize();
        vortices.push((pos, strength, radius_rad));
    }

    // Surface atmospheric pressure field `P` (hPa anomaly around 1013 hPa).
    let mut pressure: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = planet.positions[i];
            let (lat_deg, _) = vec3_to_lat_lon_deg(p);
            let abs_lat = lat_deg.abs();
            let lat_rad = abs_lat.to_radians();

            // Zonal pressure belts (balanced so land-sea thermal lows & ocean gyres genuinely
            // curve the airflow rather than locking winds into rigid horizontal latitude bands!).
            let zonal_p = -5.8 * (6.0 * lat_rad).cos();

            // Land-sea thermal pressure: warm subtropical/mid-lat continental interiors form
            // thermal lows (-9.0 hPa, pulling moist monsoon air onshore) while open subtropical
            // oceans form persistent high-pressure gyres (+8.0 hPa).
            let subtrop_band =
                smoothstep(8.0, 22.0, abs_lat) * (1.0 - smoothstep(42.0, 58.0, abs_lat));
            let land_f = land_smooth[i];
            let thermal_p = subtrop_band * (8.0 * (1.0 - land_f) - 9.0 * land_f);

            // High mountain massifs create subtle high-pressure blocking ridges.
            let elev_km = ((planet.elevation[i] - sea_level).max(0.0)) * 0.001;
            let orog_p = smoothstep(1.2, 4.5, elev_km) * 5.0;

            // Synoptic storm eddies & tropical cyclones (tropical cores damped over land).
            let mut vortex_p = 0.0_f32;
            for &(vpos, vstr, vrad) in &vortices {
                let ang = p.dot(vpos).clamp(-1.0, 1.0).acos();
                if ang < vrad * 2.8 {
                    let g = (-0.5 * (ang / vrad).powi(2)).exp();
                    let ocean_gate = if vrad < 0.18 { 1.0 - 0.75 * land_f } else { 1.0 };
                    vortex_p += vstr * g * ocean_gate;
                }
            }

            zonal_p + thermal_p + orog_p + vortex_p
        })
        .collect();

    // Light smoothing on pressure so geostrophic wind streamlines stay silky-smooth.
    let p_smooth_passes = (3 * level_steps).min(12);
    for _ in 0..p_smooth_passes {
        let prev = pressure.clone();
        pressure
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                let mut sum = prev[i] * 2.0;
                let mut wsum = 2.0_f32;
                for &nbr in &planet.neighbors[i] {
                    if nbr != NO_NEIGHBOR {
                        sum += prev[nbr as usize];
                        wsum += 1.0;
                    }
                }
                *out = sum / wsum;
            });
    }

    // Solve tangent pressure-gradient + Coriolis geostrophic rotation + mountain deflection!
    let mut wind: Vec<Vec3> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = planet.positions[i];
            let (lat_deg, _) = vec3_to_lat_lon_deg(p);
            let abs_lat = lat_deg.abs();
            let hemi_sign = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let east = Vec3::Y.cross(p).normalize_or(Vec3::X);

            // Compute tangent surface pressure gradient `grad_p` and elevation gradient `grad_z`.
            let pi = pressure[i];
            let zi = (planet.elevation[i] - sea_level).max(0.0);
            let mut grad_p = Vec3::ZERO;
            let mut grad_z = Vec3::ZERO;
            let mut w_tot = 0.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let j = nbr as usize;
                let dp_raw = planet.positions[j] - p;
                let dp = dp_raw - p * dp_raw.dot(p);
                let len2 = dp.length_squared();
                if len2 > 1e-10 {
                    let inv = 1.0 / len2;
                    grad_p += dp * ((pressure[j] - pi) * inv);
                    let zj = (planet.elevation[j] - sea_level).max(0.0);
                    grad_z += dp * ((zj - zi) * inv);
                    w_tot += 1.0;
                }
            }
            if w_tot > 0.0 {
                let scale = 2.0 / w_tot;
                grad_p *= scale;
                grad_z *= scale;
            }

            // Pressure-gradient force points High -> Low (`-grad_p`).
            let pgf = -grad_p;

            // Coriolis deflection: ~72° right in NH, ~72° left in SH over open ocean (~58° over rough land),
            // smoothly tapering to direct down-gradient convergence near the Equator.
            let base_rot_rad = if is_land[i] { 1.02_f32 } else { 1.26_f32 };
            let coriolis_t = (lat_deg.to_radians().sin() / 0.26).clamp(-1.0, 1.0);
            let rot_angle = base_rot_rad * coriolis_t;
            let (sin_a, cos_a) = rot_angle.sin_cos();
            // Right-hand rotation around outward normal `p`: negative cross turns North -> East (right in NH).
            let geo_raw = pgf * cos_a - p.cross(pgf) * sin_a;

            // Scale into realistic `earth.nullschool.net` wind speed range:
            //   0.08..0.32 = calm/land interiors (deep royal blue)
            //   0.32..0.68 = trade winds & westerlies (teal -> emerald)
            //   0.68..0.95 = strong storm-track jets (luminous lime)
            //   1.00..1.35 = intense tropical cyclone eyes ONLY (tiny warm-orange core!)
            let mut v = geo_raw * 0.0095;
            let eq_trade_core = -0.34 * (-((abs_lat / 13.0).powi(2))).exp();
            v += east * eq_trade_core;

            // Gentle background zonal bias so equatorial & mid-lat flow stays coherent.
            let lat_rad = abs_lat.to_radians();
            let band_bg = -(6.0 * lat_rad).sin();
            v += east * (band_bg * 0.14) + p.cross(east) * (hemi_sign * band_bg * 0.05);

            // Surface friction: open oceans flow faster & cleaner than rough continental interiors.
            let elev_km = zi * 0.001;
            let land_drag = if is_land[i] {
                (0.60 - 0.16 * smoothstep(0.5, 3.5, elev_km)).clamp(0.34, 0.62)
            } else {
                1.0
            };
            v *= land_drag;

            // Mountain barrier deflection: high ranges (> 1400 m) deflect upslope wind tangentially!
            let mtn_mask = smoothstep(1100.0, 2800.0, zi);
            let gz_len = grad_z.length();
            if mtn_mask > 0.01 && gz_len > 2000.0 {
                let uphill_dir = grad_z / gz_len;
                let into_wall = v.dot(uphill_dir);
                if into_wall > 0.0 {
                    // Remove 55% of the direct wall-normal climb and redirect partially along the ridge.
                    let ridge_tangent = p.cross(uphill_dir).normalize_or_zero();
                    let tang_sign = if v.dot(ridge_tangent) >= 0.0 { 1.0 } else { -1.0 };
                    v -= uphill_dir * (into_wall * 0.55 * mtn_mask);
                    v += ridge_tangent * (into_wall * 0.35 * mtn_mask * tang_sign);
                }
            }

            // Damp near exact poles to avoid coordinate singularity & clamp maximum jet speed.
            let pole_damp = (1.0 - smoothstep(83.0, 90.0, abs_lat)).max(0.05);
            v *= pole_damp;
            let spd = v.length();
            if spd > 1.45 {
                v *= 1.45 / spd;
            }
            // Ensure strictly tangent to unit sphere.
            v - p * v.dot(p)
        })
        .collect();

    // One gentle vector-smoothing pass keeps streamlines ultra-coherent across triangle edges.
    let prev_wind = wind.clone();
    wind.par_iter_mut().enumerate().for_each(|(i, out)| {
        let p = planet.positions[i];
        let mut sum = prev_wind[i] * 2.5;
        let mut wsum = 2.5_f32;
        for &nbr in &planet.neighbors[i] {
            if nbr != NO_NEIGHBOR {
                sum += prev_wind[nbr as usize];
                wsum += 1.0;
            }
        }
        let avg = sum / wsum;
        *out = avg - p * avg.dot(p);
    });

    // ------------------------------------------------------------------------
    // 2. Wind-Driven Ocean Currents, Basin Gyres & Advected Thermal Anomalies
    //    - Wind-stress Ekman forcing + basin streamfunction curl closes clockwise NH /
    //      counter-clockwise SH subtropical gyres and reversed subpolar gyres.
    //    - Coastline deflection + Western Boundary Intensification creates strong
    //      warm poleward currents (Gulf Stream / Kuroshio) and cold equatorward
    //      eastern-boundary currents (California / Humboldt / Benguela).
    //    - Downstream thermal advection carries warm/cold plumes onto continents!
    // ------------------------------------------------------------------------
    // Build a smooth basin streamfunction `psi` that vanishes on land (`land_smooth -> 1`)
    // and peaks in open ocean basins at subtropical (~28°) and subpolar (~60°) latitudes.
    let psi_gyre: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if is_land[i] {
                return 0.0;
            }
            let (lat_deg, _) = vec3_to_lat_lon_deg(planet.positions[i]);
            let abs_lat = lat_deg.abs();
            let hemi_sign = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let ocean_open = (1.0 - land_smooth[i]).clamp(0.0, 1.0);
            // Subtropical gyre peaks near 28°, subpolar reverses near 60°.
            let subtrop = smoothstep(5.0, 20.0, abs_lat) * (1.0 - smoothstep(42.0, 56.0, abs_lat));
            let subpol = smoothstep(48.0, 62.0, abs_lat) * (1.0 - smoothstep(74.0, 86.0, abs_lat));
            // Sign chosen so `p.cross(grad_psi)` circulates clockwise in NH subtropical gyres
            // (westward near equator, poleward on west side of basin, eastward at mid-latitudes).
            hemi_sign * ocean_open * (subtrop * 1.15 - subpol * 0.72)
        })
        .collect();

    let mut ocean_current: Vec<Vec3> = (0..n)
        .into_par_iter()
        .map(|i| {
            if is_land[i] {
                return Vec3::ZERO;
            }
            let p = planet.positions[i];
            let (lat_deg, _) = vec3_to_lat_lon_deg(p);
            let abs_lat = lat_deg.abs();
            let hemi_sign = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let east = Vec3::Y.cross(p).normalize_or(Vec3::X);
            let north = p.cross(east).normalize_or(Vec3::Y);

            // Estimate tangent gradients of `psi_gyre` (for closed gyre curl) and `land_smooth`
            // (points toward nearby coastlines for smooth boundary deflection).
            let psi_i = psi_gyre[i];
            let ls_i = land_smooth[i];
            let mut grad_psi = Vec3::ZERO;
            let mut grad_land = Vec3::ZERO;
            let mut w_tot = 0.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let j = nbr as usize;
                let dp_raw = planet.positions[j] - p;
                let dp = dp_raw - p * dp_raw.dot(p);
                let len2 = dp.length_squared();
                if len2 > 1e-10 {
                    let inv = 1.0 / len2;
                    grad_psi += dp * ((psi_gyre[j] - psi_i) * inv);
                    grad_land += dp * ((land_smooth[j] - ls_i) * inv);
                    w_tot += 1.0;
                }
            }
            if w_tot > 0.0 {
                let scale = 2.0 / w_tot;
                grad_psi *= scale;
                grad_land *= scale;
            }

            // 1. Wind-stress Ekman surface drift (~26° right in NH, ~26° left in SH).
            let w_vec = wind[i];
            let ekman_ang = 0.45_f32 * (lat_deg.to_radians().sin() / 0.28).clamp(-1.0, 1.0);
            let (sin_e, cos_e) = ekman_ang.sin_cos();
            let ekman_v = (w_vec * cos_e - p.cross(w_vec) * sin_e) * 0.58;

            // 2. Closed-basin geostrophic gyre circulation (`p x grad(psi)`).
            let gyre_v = p.cross(grad_psi) * 0.14;

            // 3. Antarctic / high-latitude open-ocean circumpolar drift where land is scarce.
            let acc_band = smoothstep(46.0, 56.0, abs_lat) * (1.0 - smoothstep(64.0, 74.0, abs_lat));
            let acc_v = east * (acc_band * (1.0 - ls_i).powi(2) * 0.42);

            let mut v = ekman_v + gyre_v + acc_v;

            // 4. Coastline deflection & Western Boundary Intensification (Gulf Stream / Kuroshio).
            let gl_len = grad_land.length();
            if gl_len > 0.15 {
                let n_land = grad_land / gl_len; // points into land
                let into_land = v.dot(n_land);
                if into_land > 0.0 {
                    // Remove into-land normal velocity so currents hug coastlines cleanly.
                    v -= n_land * into_land;
                }
                // Check whether land lies to the West (eastern continental coast = western ocean boundary).
                let west_land = (-n_land.dot(east)).clamp(0.0, 1.0);
                let coast_prox = smoothstep(0.08, 0.45, ls_i);
                if west_land > 0.15 && coast_prox > 0.05 {
                    let subtrop = smoothstep(10.0, 24.0, abs_lat) * (1.0 - smoothstep(46.0, 58.0, abs_lat));
                    // Intensify poleward western boundary current (Gulf Stream / Kuroshio).
                    v += north * (hemi_sign * subtrop * west_land * coast_prox * 0.48);
                    v *= 1.0 + 0.38 * west_land * coast_prox * subtrop;
                }
            }

            let pole_damp = (1.0 - smoothstep(82.0, 90.0, abs_lat)).max(0.05);
            v *= pole_damp;
            let spd = v.length();
            if spd > 1.35 {
                v *= 1.35 / spd;
            }
            v - p * v.dot(p)
        })
        .collect();

    // Smooth ocean currents strictly across ocean cells and enforce zero penetration into land.
    let smooth_current_passes = (4 * level_steps).min(12);
    for _ in 0..smooth_current_passes {
        let prev = ocean_current.clone();
        ocean_current
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                if is_land[i] {
                    *out = Vec3::ZERO;
                    return;
                }
                let p = planet.positions[i];
                let mut sum = prev[i] * 2.4;
                let mut wsum = 2.4_f32;
                let mut land_dir = Vec3::ZERO;
                for &nbr in &planet.neighbors[i] {
                    if nbr == NO_NEIGHBOR {
                        continue;
                    }
                    let j = nbr as usize;
                    if is_land[j] {
                        let dp = planet.positions[j] - p;
                        land_dir += dp - p * dp.dot(p);
                    } else {
                        sum += prev[j];
                        wsum += 1.0;
                    }
                }
                let mut v = sum / wsum;
                let ld_len = land_dir.length();
                if ld_len > 1e-5 {
                    let n_land = land_dir / ld_len;
                    let into = v.dot(n_land);
                    if into > 0.0 {
                        v -= n_land * into;
                    }
                }
                *out = v - p * v.dot(p);
            });
    }

    // Seed sea-surface thermal anomaly from meridional current transport + coastal gyre bias:
    // Poleward currents carry warm equatorial water (+°C); equatorward currents carry cold polar water (-°C).
    let mut current_anomaly = vec![0.0_f32; n];
    for i in 0..n {
        if is_land[i] {
            continue;
        }
        let p = planet.positions[i];
        let (lat_deg, _) = vec3_to_lat_lon_deg(p);
        let abs_lat = lat_deg.abs();
        let hemi_sign = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let east = Vec3::Y.cross(p).normalize_or(Vec3::X);
        let north = p.cross(east).normalize_or(Vec3::Y);

        // Meridional heat transport from actual simulated current vector.
        let poleward_flow = ocean_current[i].dot(north) * hemi_sign;
        let lat_grad_weight = smoothstep(5.0, 20.0, abs_lat) * (1.0 - smoothstep(68.0, 84.0, abs_lat));
        let mut anom = (poleward_flow * 6.5 * lat_grad_weight).clamp(-5.2, 5.8);

        // Reinforce classic eastern/western coastal boundary upwelling & western boundary warmth.
        let mut land_west = 0.0_f32;
        let mut land_east = 0.0_f32;
        for &nbr in &planet.neighbors[i] {
            if nbr != NO_NEIGHBOR && is_land[nbr as usize] {
                let dp = planet.positions[nbr as usize] - p;
                let e_proj = dp.dot(east);
                if e_proj < 0.0 {
                    land_west += -e_proj;
                } else {
                    land_east += e_proj;
                }
            }
        }
        if land_west > 0.0 || land_east > 0.0 {
            let subtropical = smoothstep(8.0, 22.0, abs_lat) * (1.0 - smoothstep(48.0, 62.0, abs_lat));
            let subpolar = smoothstep(52.0, 66.0, abs_lat) * (1.0 - smoothstep(76.0, 86.0, abs_lat));
            let coast_bias = (land_west - land_east) / (land_west + land_east).max(1e-5);
            let coast_anom = coast_bias * subtropical * 4.2 - coast_bias * subpolar * 3.6;
            anom = (anom * 0.55 + coast_anom * 0.75).clamp(-6.0, 6.0);
        }

        current_anomaly[i] = anom;
    }

    let current_passes = (8 * level_steps).min(28);

    // Advect thermal anomaly downstream along `ocean_current` and diffuse onto coastal land!
    let mut diffused_anomaly = current_anomaly.clone();
    for _ in 0..current_passes {
        let prev = diffused_anomaly.clone();
        diffused_anomaly
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                let p = planet.positions[i];
                let cv = ocean_current[i];
                let mut sum = prev[i] * 1.8;
                let mut wsum = 1.8_f32;
                for &nbr in &planet.neighbors[i] {
                    if nbr == NO_NEIGHBOR {
                        continue;
                    }
                    let j = nbr as usize;
                    let mut w = 1.0_f32;
                    if !is_land[i] && !is_land[j] {
                        // Upstream weighting: pull temperature from the direction `cv` flows FROM.
                        let dir_to_j = (planet.positions[j] - p).normalize_or_zero();
                        let upstream = (-dir_to_j.dot(cv)).max(0.0);
                        w += upstream * 2.4;
                    }
                    sum += prev[j] * w;
                    wsum += w;
                }
                let decay = if is_land[i] { 0.85 } else { 0.96 };
                let src = if is_land[i] { 0.0 } else { current_anomaly[i] * 0.24 };
                *out = ((sum / wsum) * decay + src).clamp(-6.5, 6.5);
            });
    }

    // Compute continentality (graph hops from nearest ocean cell) scaled to mesh resolution.
    let max_ocean_hops = (24 * level_steps).min(160) as u8;
    let ocean_dist_hops = compute_distance_to_ocean(&is_land, &planet.neighbors, max_ocean_hops);

    // ------------------------------------------------------------------------
    // 3. Mean Annual Temperature (Latitude + Elevation Lapse -6.5°C/km + Ocean Gyres)
    // ------------------------------------------------------------------------
    let temperature: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (lat_deg, _) = vec3_to_lat_lon_deg(planet.positions[i]);
            let abs_lat = lat_deg.abs();

            // Realistic Earth-like mean annual sea-level temperature profile:
            //   0° => ~27.5°C, 30° => ~19.5°C, 60° => ~-1°C, 90° => ~-26°C
            let lat_norm = (abs_lat / 90.0).clamp(0.0, 1.0);
            let base_t = 27.5 - 53.5 * lat_norm.powf(1.55);

            let elev_above_sea_km = (planet.elevation[i] - sea_level).max(0.0) * 0.001;
            let lapse = -6.5 * elev_above_sea_km;

            // Deep continental interiors at high latitudes are slightly colder on average,
            // moderated slightly on and immediately adjacent to large inland lakes.
            let cont_factor = (ocean_dist_hops[i] as f32 / (18.0 * level_steps as f32)).clamp(0.0, 1.0);
            let mut local_lake = lake_weights.get(i).copied().unwrap_or(0.0);
            if local_lake < 0.01 && !lake_weights.is_empty() {
                for &nbr in &planet.neighbors[i] {
                    if nbr != NO_NEIGHBOR {
                        local_lake = local_lake.max(lake_weights[nbr as usize] * 0.65);
                    }
                }
            }
            let lake_mod = 1.0 - 0.45 * local_lake;
            let cont_cool = -3.0 * cont_factor * smoothstep(35.0, 65.0, abs_lat) * lake_mod;

            (base_t + lapse + diffused_anomaly[i] + cont_cool).clamp(-45.0, 38.0)
        })
        .collect();

    // ------------------------------------------------------------------------
    // 4. Moisture Advection Along Prevailing Winds, Orographic Rain & Rain Shadows
    // ------------------------------------------------------------------------
    // Precompute each vertex's primary upwind neighbor (neighbor `j` such that wind at `j`
    // points most strongly toward `i`).
    let upwind_neighbor: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let pos_i = planet.positions[i];
            let mut best_nbr = NO_NEIGHBOR;
            let mut best_score = 0.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let j = nbr as usize;
                let dir_ji = (pos_i - planet.positions[j]).normalize_or_zero();
                let score = wind[j].dot(dir_ji);
                if score > best_score {
                    best_score = score;
                    best_nbr = nbr;
                }
            }
            best_nbr
        })
        .collect();

    // Iteratively advect atmospheric humidity along wind trajectories (scaled cleanly by level
    // so ocean moisture crosses full Eurasian-scale continents consistently at L6, L7, L8 & L9).
    let advection_passes = match planet.level {
        0..=6 => 34usize,
        7 => 60usize,
        8 => 84usize,
        _ => 104usize,
    };
    // Per-hop condensation scales strictly inversely with vertex density (`1 / 2^(L-6)`) so
    // moisture penetration per 1,000 km inland stays physically invariant across L6..L9!
    let hop_condense_scale = 1.0 / (level_steps as f32);

    let mut humidity = vec![0.0_f32; n];
    let mut precip_accum = vec![0.0_f32; n];

                // Seed initial ocean & large inland lake evaporation.
    for i in 0..n {
        if !is_land[i] {
            let temp_evap = ((temperature[i] + 15.0) / 45.0).clamp(0.18, 1.25);
            let warm_boost = 1.0 + (diffused_anomaly[i] * 0.05).clamp(-0.25, 0.30);
            humidity[i] = (0.85 * temp_evap * warm_boost).clamp(0.15, 1.35);
        } else {
            let lw = lake_weights.get(i).copied().unwrap_or(0.0);
            if lw > 0.01 && temperature[i] > -2.0 {
                let temp_evap = ((temperature[i] + 15.0) / 45.0).clamp(0.18, 1.20);
                humidity[i] = (0.28 + 0.45 * lw * temp_evap).clamp(0.25, 0.95);
            } else {
                humidity[i] = 0.28;
            }
        }
    }

    for _pass in 0..advection_passes {
        let prev_h = humidity.clone();
        let next: Vec<(f32, f32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (lat_deg, _) = vec3_to_lat_lon_deg(planet.positions[i]);
                let abs_lat = lat_deg.abs();

                // Gather upwind moisture (70% primary upwind + 30% local smoothing for cross-wind mixing).
                let up = upwind_neighbor[i];
                let mut incoming = if up != NO_NEIGHBOR {
                    prev_h[up as usize]
                } else {
                    prev_h[i]
                };

                let mut nbr_avg = 0.0_f32;
                let mut nbr_cnt = 0.0_f32;
                for &nbr in &planet.neighbors[i] {
                    if nbr != NO_NEIGHBOR {
                        nbr_avg += prev_h[nbr as usize];
                        nbr_cnt += 1.0;
                    }
                }
                if nbr_cnt > 0.0 {
                    incoming = incoming * 0.78 + (nbr_avg / nbr_cnt) * 0.22;
                }

                if !is_land[i] {
                    // Ocean recharges humidity rapidly based on sea-surface temperature.
                    let temp_evap = ((temperature[i] + 15.0) / 45.0).clamp(0.18, 1.25);
                    let warm_boost = 1.0 + (diffused_anomaly[i] * 0.05).clamp(-0.25, 0.30);
                    let eq_h = (0.90 * temp_evap * warm_boost).clamp(0.15, 1.35);
                    let h = incoming * 0.45 + eq_h * 0.55;
                    let sea_rain = h * 1100.0;
                    return (h, sea_rain);
                }

                // Land cell: compute upwind elevation rise -> orographic uplift vs. leeward rain shadow!
                let elev_i = (planet.elevation[i] - sea_level).max(0.0);
                let elev_up = if up != NO_NEIGHBOR {
                    (planet.elevation[up as usize] - sea_level).max(0.0)
                } else {
                    elev_i
                };
                let rise_km = (elev_i - elev_up) * 0.001;
                let cont_factor =
                    (ocean_dist_hops[i] as f32 / (22.0 * level_steps as f32)).clamp(0.0, 1.0);

                // Hadley circulation rainfall bands (physically asymmetric East vs. West coasts!):
                // - Wet Equatorial ITCZ (0°..15° -> Amazon, Congo, Maritime Continent rainforests)
                // - Subtropical High Belt (20°..34°): harsh deserts on cold-current WEST coasts &
                //   continental interiors (Sahara/Namib/Atacama/Outback), while warm-current EAST
                //   coasts receive humid subtropical/monsoon rainfall (Florida, S. China, E. Brazil)!
                // - Wet Mid-Latitude Storm Tracks (38°..62° -> Europe, Eastern NA, East Asia)
                // - Dry Cold Polar High (70°..90°)
                let itcz_env = (-((abs_lat / 15.5).powi(2))).exp();
                let itcz_wet = 1.0 + 1.05 * itcz_env;
                let warm_east_relief =
                    smoothstep(-0.2, 2.2, diffused_anomaly[i]) * (1.0 - 0.55 * cont_factor);
                let subtrop_dry_strength = 0.56 * (1.0 - 0.68 * warm_east_relief);
                let subtrop_dry =
                    1.0 - subtrop_dry_strength * (-(((abs_lat - 27.0) / 7.5).powi(2))).exp();
                let storm_env = (-(((abs_lat - 49.0) / 13.5).powi(2))).exp();
                let storm_track = 1.0 + 0.58 * storm_env;
                let polar_dry = 1.0 - 0.50 * smoothstep(68.0, 85.0, abs_lat);
                let band_factor = (itcz_wet * subtrop_dry * storm_track * polar_dry).clamp(0.22, 2.30);

                // Cold coastal currents suppress convection (Atacama / Namib coastal deserts!).
                let cold_suppress = if diffused_anomaly[i] < -1.0 {
                    (1.0 + diffused_anomaly[i] * 0.10).clamp(0.45, 1.0)
                } else {
                    1.0 + (diffused_anomaly[i] * 0.05).clamp(0.0, 0.25)
                };

                // Orographic precipitation: air forced upslope condenses heavily, stripping moisture
                // so the leeward side enters a realistic (not totally sterile) rain shadow.
                let orographic_dump = if rise_km > 0.05 {
                    (rise_km * 0.40).clamp(0.0, 0.54)
                } else {
                    0.0
                };
                let base_condense =
                    (0.095 * band_factor * cold_suppress * hop_condense_scale).clamp(0.008, 0.34);
                let rain_frac = (base_condense + orographic_dump).clamp(0.008, 0.72);

                // Lake-effect evaporation: large unfrozen inland lakes recharge passing air masses
                // so prevailing winds carry moisture onto the downwind shore!
                let lake_w = lake_weights.get(i).copied().unwrap_or(0.0);
                let lake_evap_recharge = if lake_w > 0.01 && temperature[i] > -2.0 {
                    let temp_evap = ((temperature[i] + 15.0) / 45.0).clamp(0.18, 1.25);
                    let lake_eq = (0.88 * temp_evap).clamp(0.20, 1.15);
                    let deficit = (lake_eq - incoming).max(0.0);
                    deficit * (0.52 * lake_w * hop_condense_scale.sqrt()).clamp(0.08, 0.56)
                } else {
                    0.0
                };

                let dropped = incoming * rain_frac;
                // High mountain barriers (> 2000 m) strip & block moisture passage (real rain shadows).
                let barrier_loss = smoothstep(1800.0, 4800.0, elev_i) * (0.19 * hop_condense_scale);
                let lowland_factor = 1.0 - smoothstep(1400.0, 3200.0, elev_i);
                // Equatorial ITCZ convergence & rainforest canopy evapotranspiration ("flying rivers").
                let canopy_recycle = dropped * (0.64 * itcz_env * lowland_factor * cold_suppress);
                let itcz_conv_recharge =
                    0.080 * hop_condense_scale * itcz_env * lowland_factor * cold_suppress;
                // Mid-latitude baroclinic storm tracks & temperate forest/soil evapotranspiration:
                // sustains Western & Central Europe, Eastern NA, and Siberia forests while still
                // tapering into Central Asian steppe (`BSk`) deep inland or behind mountain ranges!
                let ocean_prox = 1.0 - 0.55 * cont_factor;
                let temperate_recycle =
                    dropped * (0.60 * storm_env * lowland_factor * ocean_prox * cold_suppress);
                let storm_recharge = 0.058
                    * hop_condense_scale
                    * storm_env
                    * lowland_factor
                    * ocean_prox
                    * cold_suppress;
                // Gentle baseline savanna/grassland soil evapotranspiration across 15°..40° so wide
                // continents form natural savanna & steppe belts rather than wall-to-wall desert.
                let base_soil_recycle =
                    dropped * (0.28 * lowland_factor * (1.0 - 0.40 * cont_factor) * cold_suppress);
                let base_soil_recharge =
                    0.016 * hop_condense_scale * lowland_factor * (1.0 - 0.45 * cont_factor) * cold_suppress;

                let remaining_h = (incoming - dropped
                    + lake_evap_recharge
                    + canopy_recycle
                    + itcz_conv_recharge
                    + temperate_recycle
                    + storm_recharge
                    + base_soil_recycle
                    + base_soil_recharge
                    - incoming * barrier_loss)
                    .clamp(0.02, 1.40);

                // Convert condensed moisture fraction into annual rainfall (mm/yr), rescaled back
                // by `1 / hop_condense_scale` so annual mm/yr stays invariant across L6..L9!
                let rain_mm =
                    (dropped / hop_condense_scale) * 11_400.0 * band_factor.powf(0.35) * cold_suppress;
                (remaining_h, rain_mm)
            })
            .collect();

        for i in 0..n {
            humidity[i] = next[i].0;
            precip_accum[i] = next[i].1;
        }
    }

    // Light single-pass smoothing on rainfall + user `moisture_multiplier`.
    let mult = config.moisture_multiplier.clamp(0.35, 2.0);
    let rainfall: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut sum = precip_accum[i] * 2.0;
            let mut cnt = 2.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr != NO_NEIGHBOR {
                    sum += precip_accum[nbr as usize];
                    cnt += 1.0;
                }
            }
            ((sum / cnt) * mult).clamp(15.0, 4800.0)
        })
        .collect();

    // ------------------------------------------------------------------------
    // 5. Two-Season (Summer vs Winter) Biome Classification (16 Land Zones + Ocean)
    // ------------------------------------------------------------------------
    let biome: Vec<u8> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !is_land[i] {
                return KoppenBiome::Ocean as u8;
            }
            let (lat_deg, _) = vec3_to_lat_lon_deg(planet.positions[i]);
            let abs_lat = lat_deg.abs();
            let elev_m = (planet.elevation[i] - sea_level).max(0.0);
            let t_mean = temperature[i];
            let p_ann = rainfall[i];
            let cont_factor = (ocean_dist_hops[i] as f32 / (18.0 * level_steps as f32)).clamp(0.0, 1.0);

            // Seasonal temperature amplitude (larger in mid/high latitude continental interiors).
            let seasonal_amp = (2.0 + 19.0 * (abs_lat / 60.0).clamp(0.0, 1.0) * (0.42 + 0.58 * cont_factor))
                .clamp(1.5, 28.0);
            let t_warm = t_mean + seasonal_amp * 0.5;
            let t_cold = t_mean - seasonal_amp * 0.5;

            // Two-season precipitation split from shifting ITCZ (±12°) & Subtropical High (±7°):
            // - Outer tropics (8°..24°): wet summer ITCZ, dry winter Hadley subsidence -> Savanna/Monsoon!
            // - Subtropical west coasts (28°..45°): dry summer High, wet winter westerlies -> Mediterranean!
            // - Warm east coasts (20°..38°): wet summer thermal monsoon -> Humid Subtropical!
            let summer_itcz = (-(((abs_lat - 12.0) / 11.5).powi(2))).exp();
            let winter_itcz = (-(((abs_lat + 12.0) / 11.5).powi(2))).exp();
            let summer_subtrop_dry = (-(((abs_lat - 35.0) / 8.0).powi(2))).exp();
            let winter_storm = (-(((abs_lat - 41.0) / 11.5).powi(2))).exp();
            let west_coast_bias = (1.0 - smoothstep(-0.8, 1.4, diffused_anomaly[i])) * (1.0 - 0.55 * cont_factor);
            let east_monsoon = smoothstep(0.0, 2.5, diffused_anomaly[i]) * (0.4 + 0.6 * cont_factor);

            let summer_w = (0.50
                + 0.42 * summer_itcz
                + 0.28 * east_monsoon
                - 0.36 * summer_subtrop_dry * west_coast_bias)
                .clamp(0.12, 0.90);
            let winter_w = (0.50
                + 0.35 * winter_itcz
                + 0.34 * winter_storm * west_coast_bias
                - 0.25 * summer_itcz)
                .clamp(0.10, 0.88);
            let w_sum = (summer_w + winter_w).max(0.01);
            let p_summer = p_ann * (summer_w / w_sum);
            let p_winter = p_ann * (winter_w / w_sum);

            classify_biome_seasonal(
                abs_lat,
                elev_m,
                t_mean,
                t_warm,
                t_cold,
                p_ann,
                p_summer,
                p_winter,
                diffused_anomaly[i],
                cont_factor,
            ) as u8
        })
        .collect();

    planet.wind = wind;
    planet.temperature = temperature;
    planet.rainfall = rainfall;
    planet.biome = biome;

    ClimateDiagnostics {
        current_anomaly_c: diffused_anomaly,
        ocean_current,
    }
}

/// Classifies a single land cell using two-season temperature, precipitation, and elevation
/// into 16 real-Earth ecological / Köppen-Geiger biomes (including Montane & seasonal Mediterranean/Savanna).
#[allow(clippy::too_many_arguments)]
pub fn classify_biome_seasonal(
    abs_lat_deg: f32,
    elev_m: f32,
    t_mean: f32,
    t_warm: f32,
    t_cold: f32,
    p_ann_mm: f32,
    p_summer_mm: f32,
    p_winter_mm: f32,
    coastal_current_c: f32,
    cont_factor: f32,
) -> KoppenBiome {
    // 1. Polar Ice Sheet / Glaciers
    if t_warm < 0.0 || (abs_lat_deg >= 73.0 && t_mean < -6.0) {
        return KoppenBiome::EF;
    }

    // 2. Montane (Alpine Forest & Meadow — Alps, Caucasus, Rockies, Andes, Himalayas)
    //    Elevation threshold tapers naturally with latitude (~2300 m in tropics -> ~1250 m at 55°).
    let montane_elev_m = 2350.0 - 1150.0 * smoothstep(15.0, 58.0, abs_lat_deg);
    if abs_lat_deg < 64.0 && elev_m >= montane_elev_m {
        return KoppenBiome::Montane;
    }

    // 3. Polar / Subpolar Tundra
    if t_warm < 10.0 {
        return KoppenBiome::ET;
    }

    // 4. Arid & Semi-Arid (Desert, Semidesert, Grass Steppe)
    let p_thresh = (20.0 * t_mean.max(0.0) + 260.0).max(240.0);
    if p_ann_mm < p_thresh * 0.50 {
        return if t_mean >= 17.5 {
            KoppenBiome::BWh
        } else {
            KoppenBiome::BWk
        };
    }
    if p_ann_mm < p_thresh * 0.96 {
        return if t_mean >= 17.5 {
            KoppenBiome::BSh
        } else {
            KoppenBiome::BSk
        };
    }

    // 5. Tropical (Rainforest, Monsoon, Savanna — driven by true Summer/Winter seasonality!)
    if t_cold >= 17.5 {
        let winter_ratio = p_winter_mm / p_ann_mm.max(1.0);
        if p_ann_mm >= 1650.0 && abs_lat_deg < 13.5 && winter_ratio >= 0.30 {
            return KoppenBiome::Af;
        }
        if p_ann_mm >= 1250.0 && (p_summer_mm > p_winter_mm * 1.25 || abs_lat_deg < 16.0) {
            return KoppenBiome::Am;
        }
        return KoppenBiome::Aw;
    }

    // 6. Temperate (Mediterranean, Subtropical Forest, Atlantic / Oceanic Forest)
    if t_cold >= -2.5 {
        // True Mediterranean: dry summer / wet winter in 28°..46° latitudes!
        let dry_summer = p_winter_mm > p_summer_mm * 1.22;
        if (28.0..=46.0).contains(&abs_lat_deg)
            && ((dry_summer && p_ann_mm < 1150.0) || (coastal_current_c <= 0.35 && p_ann_mm < 860.0))
        {
            return KoppenBiome::Csa;
        }
        if t_warm >= 22.0 {
            return KoppenBiome::Cfa;
        }
        return KoppenBiome::Cfb;
    }

    // 7. Continental & Boreal (Central Mixed -> Eastern Mixed -> Boreal Forest / Taiga)
    if t_mean < 2.2 || abs_lat_deg >= 57.5 {
        KoppenBiome::Dfc
    } else if cont_factor < 0.42 && t_warm >= 20.5 {
        KoppenBiome::Dfa
    } else {
        KoppenBiome::Dfb
    }
}

/// Legacy 6-argument wrapper preserved for compatibility.
pub fn classify_koppen(
    abs_lat_deg: f32,
    t_mean: f32,
    t_warm: f32,
    t_cold: f32,
    p_ann_mm: f32,
    coastal_current_c: f32,
) -> KoppenBiome {
    classify_biome_seasonal(
        abs_lat_deg,
        0.0,
        t_mean,
        t_warm,
        t_cold,
        p_ann_mm,
        p_ann_mm * 0.5,
        p_ann_mm * 0.5,
        coastal_current_c,
        0.35,
    )
}

/// Multi-source BFS hop distance from every cell to the nearest ocean cell.
fn compute_distance_to_ocean(is_land: &[bool], neighbors: &[[u32; 6]], max_hops: u8) -> Vec<u8> {
    let n = is_land.len();
    let mut dist = vec![u8::MAX; n];
    let mut frontier = Vec::with_capacity(n / 4);

    for (i, &land) in is_land.iter().enumerate() {
        if !land {
            dist[i] = 0;
            frontier.push(i as u32);
        }
    }

    let mut next_frontier = Vec::new();
    for hop in 1..=max_hops {
        next_frontier.clear();
        for &u in &frontier {
            for &nbr in &neighbors[u as usize] {
                if nbr != NO_NEIGHBOR && dist[nbr as usize] == u8::MAX {
                    dist[nbr as usize] = hop;
                    next_frontier.push(nbr);
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    for d in &mut dist {
        if *d == u8::MAX {
            *d = max_hops;
        }
    }
    dist
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn splitmix64_climate(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    #[test]
    fn climate_generates_six_band_winds_and_koppen_biomes() {
        let mut world = World::with_level(2026_0404, 4);
        let diag = simulate_climate(&mut world.physical, ClimateConfig::default());
        let n = world.physical.positions.len();

        assert_eq!(world.physical.wind.len(), n);
        assert_eq!(world.physical.rainfall.len(), n);
        assert_eq!(world.physical.biome.len(), n);
        assert_eq!(diag.current_anomaly_c.len(), n);

        // Verify trade winds blow westward at ~15° lat and westerlies blow eastward at ~45° lat.
        let mut trade_east_sum = 0.0_f32;
        let mut trade_cnt = 0;
        let mut west_east_sum = 0.0_f32;
        let mut west_cnt = 0;

        for i in 0..n {
            let p = world.physical.positions[i];
            let (lat_deg, _) = vec3_to_lat_lon_deg(p);
            let east = Vec3::Y.cross(p).normalize_or(Vec3::X);
            let z_wind = world.physical.wind[i].dot(east);
            if (10.0..=20.0).contains(&lat_deg.abs()) {
                trade_east_sum += z_wind;
                trade_cnt += 1;
            } else if (40.0..=50.0).contains(&lat_deg.abs()) {
                west_east_sum += z_wind;
                west_cnt += 1;
            }

            assert!(world.physical.rainfall[i].is_finite() && world.physical.rainfall[i] > 0.0);
            assert!(world.physical.biome[i] <= KoppenBiome::Montane as u8);
        }

        assert!(trade_cnt > 0 && trade_east_sum < 0.0, "Trade winds should blow westward");
        assert!(west_cnt > 0 && west_east_sum > 0.0, "Mid-latitude westerlies should blow eastward");
    }

    #[test]
    fn equatorial_belt_produces_lush_tropical_rainforest_not_only_desert() {
        let world = World::new(2026_0101);
        let mut eq_land = 0usize;
        let mut eq_rainforest_or_monsoon = 0usize;
        let mut eq_desert = 0usize;

        let mut total_land = 0usize;
        let mut total_desert = 0usize;
        let mut temp_land = 0usize;
        let mut temp_forest = 0usize;
        let mut temp_desert = 0usize;

        for (i, &p) in world.physical.positions.iter().enumerate() {
            let (lat_deg, _) = vec3_to_lat_lon_deg(p);
            let abs_lat = lat_deg.abs();
            if world.physical.elevation[i] <= 0.0 {
                continue;
            }
            total_land += 1;
            let b = KoppenBiome::from_id(world.physical.biome[i]);
            if matches!(b, KoppenBiome::BWh | KoppenBiome::BWk) {
                total_desert += 1;
            }
            if abs_lat <= 14.0 {
                eq_land += 1;
                match b {
                    KoppenBiome::Af | KoppenBiome::Am => eq_rainforest_or_monsoon += 1,
                    KoppenBiome::BWh => eq_desert += 1,
                    _ => {}
                }
            } else if (36.0..=60.0).contains(&abs_lat) {
                temp_land += 1;
                match b {
                    KoppenBiome::Cfb
                    | KoppenBiome::Cfa
                    | KoppenBiome::Csa
                    | KoppenBiome::Dfb
                    | KoppenBiome::Dfa
                    | KoppenBiome::Dfc => temp_forest += 1,
                    KoppenBiome::BWh | KoppenBiome::BWk => temp_desert += 1,
                    _ => {}
                }
            }
        }

        assert!(eq_land > 100, "Expected equatorial land on default Level-7 world");
        assert!(
            eq_rainforest_or_monsoon > eq_desert,
            "Equatorial belt should favor lush Af/Am rainforest over BWh desert \
             (eq_land={eq_land}, Af+Am={eq_rainforest_or_monsoon}, BWh={eq_desert})"
        );
        assert!(temp_land > 100, "Expected mid-latitude land on default Level-7 world");
        assert!(
            temp_forest > temp_desert,
            "Mid-latitude belt (36°–60°) should produce abundant Europe-style temperate/continental forests \
             (temp_land={temp_land}, forest={temp_forest}, desert={temp_desert})"
        );
        let desert_frac = total_desert as f32 / total_land.max(1) as f32;
        assert!(
            desert_frac <= 0.28,
            "Global desert fraction should stay Earth-like (<= 28%), got {:.1}% ({total_desert}/{total_land})",
            desert_frac * 100.0
        );
    }

    #[test]
    fn ocean_currents_form_tangent_ocean_gyres_with_warm_and_cold_anomalies() {
        let world = World::with_level_and_config(2026_0515, 4, crate::TectonicConfig::fresh());
        let n = world.physical.positions.len();
        assert_eq!(world.climate_diag.ocean_current.len(), n);
        assert_eq!(world.climate_diag.current_anomaly_c.len(), n);

        let sea = world.climate_config.sea_level_offset_m;
        let mut ocean_moving = 0usize;
        let mut max_warm = f32::NEG_INFINITY;
        let mut min_cold = f32::INFINITY;

        for i in 0..n {
            let v = world.climate_diag.ocean_current[i];
            assert!(v.is_finite());
            if world.physical.elevation[i] > sea {
                assert_eq!(v, Vec3::ZERO, "Ocean current must be zero on land");
            } else {
                // Strictly tangent to unit sphere.
                assert!(
                    v.dot(world.physical.positions[i]).abs() < 1e-4,
                    "Ocean current must be tangent to sphere"
                );
                if v.length() > 0.05 {
                    ocean_moving += 1;
                }
                let anom = world.climate_diag.current_anomaly_c[i];
                max_warm = max_warm.max(anom);
                min_cold = min_cold.min(anom);
            }
        }

        assert!(ocean_moving > n / 4, "Expected active ocean currents across open ocean");
        assert!(max_warm > 1.5, "Expected warm poleward currents (+1.5 C+), got {max_warm}");
        assert!(min_cold < -1.5, "Expected cold equatorward currents (-1.5 C-), got {min_cold}");
    }

    #[test]
    fn inland_lakes_boost_downwind_rainfall_via_lake_effect_evaporation() {
        let mut dry_world = World::with_level_and_config(2026_0101, 4, crate::TectonicConfig::fresh());
        let mut lake_world = dry_world.clone();

        // Compare identical terrain with zero lake weights vs. synthetic warm inland lake basin.
        let n = dry_world.physical.positions.len();
        let sea = dry_world.climate_config.sea_level_offset_m;
        let mut fake_lakes = vec![0.0_f32; n];
        let mut lake_cells = 0usize;
        for i in 0..n {
            let (lat_deg, _) = vec3_to_lat_lon_deg(dry_world.physical.positions[i]);
            if dry_world.physical.elevation[i] > sea && lat_deg.abs() < 45.0 {
                fake_lakes[i] = 0.85;
                lake_cells += 1;
            }
        }
        assert!(lake_cells > 50);

        simulate_climate_with_lakes(&mut dry_world.physical, dry_world.climate_config, &[]);
        simulate_climate_with_lakes(&mut lake_world.physical, lake_world.climate_config, &fake_lakes);

        let mut dry_land_sum = 0.0_f32;
        let mut lake_land_sum = 0.0_f32;
        let mut land_cnt = 0usize;
        for i in 0..n {
            if dry_world.physical.elevation[i] > sea && dry_world.physical.rainfall[i] < 650.0 {
                dry_land_sum += dry_world.physical.rainfall[i];
                lake_land_sum += lake_world.physical.rainfall[i];
                land_cnt += 1;
            }
        }
        assert!(land_cnt > 10, "Expected semi-arid/arid land cells to test lake-effect recharge");
        let dry_avg = dry_land_sum / land_cnt as f32;
        let lake_avg = lake_land_sum / land_cnt as f32;
        assert!(
            lake_avg > dry_avg + 20.0,
            "Expected inland lake evaporation to boost arid/semi-arid land rainfall (dry={dry_avg:.1}, lake={lake_avg:.1})"
        );
    }
}
