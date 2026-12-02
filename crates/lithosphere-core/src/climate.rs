//! Atmospheric circulation, ocean gyres, orographic precipitation & rain shadows,
//! and 15-zone Köppen-Geiger biome classification (ARCHITECTURE.md §4.3).

use crate::sphere::{NO_NEIGHBOR, vec3_to_lat_lon_deg};
use crate::world::PhysicalPlanet;
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Simplified 15-zone Köppen-Geiger climate classification + Ocean (`0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum KoppenBiome {
    Ocean = 0,
    Af = 1,  // Tropical Rainforest
    Am = 2,  // Tropical Monsoon
    Aw = 3,  // Tropical Savanna
    BWh = 4, // Hot Desert
    BWk = 5, // Cold Desert
    BSh = 6, // Hot Steppe
    BSk = 7, // Cold Steppe
    Csa = 8, // Mediterranean
    Cfa = 9, // Humid Subtropical
    Cfb = 10, // Oceanic / Temperate Maritime
    Dfa = 11, // Hot-Summer Humid Continental
    Dfb = 12, // Warm-Summer Humid Continental
    Dfc = 13, // Subarctic / Taiga
    ET = 14,  // Tundra
    EF = 15,  // Polar Ice Cap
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
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ocean => "Ocean",
            Self::Af => "Tropical Rainforest",
            Self::Am => "Tropical Monsoon",
            Self::Aw => "Tropical Savanna",
            Self::BWh => "Hot Desert",
            Self::BWk => "Cold Desert",
            Self::BSh => "Hot Steppe",
            Self::BSk => "Cold Steppe",
            Self::Csa => "Mediterranean",
            Self::Cfa => "Humid Subtropical",
            Self::Cfb => "Oceanic",
            Self::Dfa => "Humid Continental",
            Self::Dfb => "Warm Continental",
            Self::Dfc => "Subarctic Taiga",
            Self::ET => "Tundra",
            Self::EF => "Ice Cap",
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

/// Auxiliary climate diagnostics (ocean current thermal anomaly for visualization & telemetry).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClimateDiagnostics {
    /// Signed ocean/coastal current temperature anomaly in Celsius (`-6.0` cold .. `+6.0` warm).
    pub current_anomaly_c: Vec<f32>,
}

/// Runs the full atmospheric wind, ocean gyre, temperature, orographic rainfall, and
/// Köppen-Geiger biome pipeline onto `planet`.
pub fn simulate_climate(
    planet: &mut PhysicalPlanet,
    config: ClimateConfig,
) -> ClimateDiagnostics {
    let n = planet.positions.len();
    let sea_level = config.sea_level_offset_m;
    let is_land: Vec<bool> = planet.elevation.iter().map(|&z| z > sea_level).collect();

    // ------------------------------------------------------------------------
    // 1. 6-Band Prevailing Winds (Hadley / Ferrel / Polar cells)
    //    - 0°..30°: Trade winds blowing Westward & Equatorward
    //    - 30°..60°: Prevailing Westerlies blowing Eastward & Poleward
    //    - 60°..90°: Polar Easterlies blowing Westward & Equatorward
    // ------------------------------------------------------------------------
    let wind: Vec<Vec3> = planet
        .positions
        .par_iter()
        .map(|&p| {
            let (lat_deg, _) = vec3_to_lat_lon_deg(p);
            let east = Vec3::Y.cross(p).normalize_or(Vec3::X);
            let north = p.cross(east).normalize_or(Vec3::Y);
            let abs_lat = lat_deg.abs();
            let hemi_sign = if lat_deg >= 0.0 { 1.0 } else { -1.0 };

            // 6-band atmospheric circulation via `-sin(6 * |lat|)` plus an equatorial Trade-Wind
            // easterly core so wind NEVER stalls to zero at 0° latitude (driving steady Pacific /
            // Atlantic / Indian moisture across equatorial continents like Borneo, Congo & Amazon!):
            //   0..30°  => negative (Trade Winds: Westward & converging Equatorward into ITCZ)
            //   30..60° => positive (Westerlies: Eastward & Poleward)
            //   60..90° => negative (Polar Easterlies: Westward & Equatorward)
            let lat_rad = abs_lat.to_radians();
            let band_wave = -(6.0 * lat_rad).sin();
            let eq_trade_core = -0.82 * (-((abs_lat / 11.5).powi(2))).exp();
            let zonal = (band_wave + eq_trade_core).clamp(-1.15, 1.0);
            let meridional = hemi_sign * band_wave * 0.45;
            // Damp near exact poles to avoid singularity.
            let pole_damp = (1.0 - smoothstep(82.0, 90.0, abs_lat)).max(0.05);

            (east * zonal + north * meridional) * pole_damp
        })
        .collect();

    // ------------------------------------------------------------------------
    // 2. Ocean Gyres & Warm/Cold Coastal Current Anomalies
    //    Equatorial westward flow deflects poleward along EASTERN continental coasts
    //    (warm Gulf Stream / Kuroshio-style currents) and returns equatorward along
    //    WESTERN continental coasts (cold California / Humboldt / Benguela currents).
    // ------------------------------------------------------------------------
    let mut current_anomaly = vec![0.0_f32; n];
    for i in 0..n {
        if is_land[i] {
            continue;
        }
        let p = planet.positions[i];
        let (lat_deg, _) = vec3_to_lat_lon_deg(p);
        let abs_lat = lat_deg.abs();
        let east = Vec3::Y.cross(p).normalize_or(Vec3::X);

        // Detect whether land lies directly to our West (making us an eastern continental coast -> warm!)
        // or directly to our East (making us a western continental coast -> cold!).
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
            // Subtropical gyres peak between 15°..55° latitude; subpolar gyres reverse gently above 58°.
            let subtropical = smoothstep(8.0, 22.0, abs_lat) * (1.0 - smoothstep(48.0, 62.0, abs_lat));
            let subpolar = smoothstep(52.0, 66.0, abs_lat) * (1.0 - smoothstep(76.0, 86.0, abs_lat));

            // In subtropical gyres: East coast (land_west) = warm (+5.5°C), West coast (land_east) = cold (-5.0°C).
            // In subpolar gyres (like North Atlantic Drift / Gulf Stream extension): West coast warms (+4.5°C) while East coast cools (-3.5°C).
            let coast_bias = (land_west - land_east) / (land_west + land_east).max(1e-5);
            current_anomaly[i] = coast_bias * subtropical * 5.5 - coast_bias * subpolar * 4.5;
        }
    }

    // Scale hop-based diffusion & advection counts cleanly for mesh level (L6=1x, L7=2x, L8=4x, L9=8x)
    // so coastal currents and moisture penetrate the exact same real-world km inland at every level!
    let level_steps: usize = 1usize << (planet.level.saturating_sub(6).min(3) as usize);
    let current_passes = (6 * level_steps).min(24);

    // Diffuse coastal current anomaly smoothly into nearby ocean & coastal land.
    let mut diffused_anomaly = current_anomaly.clone();
    for _ in 0..current_passes {
        let prev = diffused_anomaly.clone();
        diffused_anomaly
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
                // Preserve stronger signal on ocean and coastal margins; decay gently inland.
                let decay = if is_land[i] { 0.85 } else { 0.95 };
                *out = (sum / wsum) * decay + current_anomaly[i] * 0.22;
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

            // Deep continental interiors at high latitudes are slightly colder on average.
            let cont_factor = (ocean_dist_hops[i] as f32 / (18.0 * level_steps as f32)).clamp(0.0, 1.0);
            let cont_cool = -3.0 * cont_factor * smoothstep(35.0, 65.0, abs_lat);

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

    // Seed initial ocean evaporation (warmer oceans & warm currents evaporate much more moisture!).
    for i in 0..n {
        if !is_land[i] {
            let temp_evap = ((temperature[i] + 15.0) / 45.0).clamp(0.18, 1.25);
            let warm_boost = 1.0 + (diffused_anomaly[i] * 0.05).clamp(-0.25, 0.30);
            humidity[i] = (0.85 * temp_evap * warm_boost).clamp(0.15, 1.35);
        } else {
            humidity[i] = 0.25;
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
                // so the leeward side enters a stark rain shadow!
                let orographic_dump = if rise_km > 0.05 {
                    (rise_km * 0.48).clamp(0.0, 0.65)
                } else {
                    0.0
                };
                let base_condense =
                    (0.095 * band_factor * cold_suppress * hop_condense_scale).clamp(0.008, 0.34);
                let rain_frac = (base_condense + orographic_dump).clamp(0.008, 0.76);

                let dropped = incoming * rain_frac;
                // High mountain barriers (> 2000 m) strip & block moisture passage (real rain shadows).
                let barrier_loss = smoothstep(1800.0, 4800.0, elev_i) * (0.26 * hop_condense_scale);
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
                let remaining_h = (incoming - dropped + canopy_recycle + itcz_conv_recharge
                    + temperate_recycle
                    + storm_recharge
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
    // 5. Köppen-Geiger Biome Classification (15 Land Zones + Ocean)
    // ------------------------------------------------------------------------
    let biome: Vec<u8> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !is_land[i] {
                return KoppenBiome::Ocean as u8;
            }
            let (lat_deg, _) = vec3_to_lat_lon_deg(planet.positions[i]);
            let abs_lat = lat_deg.abs();
            let t_mean = temperature[i];
            let p_ann = rainfall[i];
            let cont_factor = (ocean_dist_hops[i] as f32 / (18.0 * level_steps as f32)).clamp(0.0, 1.0);

            // Estimate seasonal temperature amplitude (larger in mid/high latitude continental interiors).
            let seasonal_amp = (2.0 + 18.0 * (abs_lat / 60.0).clamp(0.0, 1.0) * (0.45 + 0.55 * cont_factor))
                .clamp(1.5, 26.0);
            let t_warm = t_mean + seasonal_amp * 0.5;
            let t_cold = t_mean - seasonal_amp * 0.5;

            classify_koppen(abs_lat, t_mean, t_warm, t_cold, p_ann, diffused_anomaly[i]) as u8
        })
        .collect();

    planet.wind = wind;
    planet.temperature = temperature;
    planet.rainfall = rainfall;
    planet.biome = biome;

    ClimateDiagnostics {
        current_anomaly_c: diffused_anomaly,
    }
}

/// Classifies a single land cell into one of the 15 simplified Köppen-Geiger biomes.
pub fn classify_koppen(
    abs_lat_deg: f32,
    t_mean: f32,
    t_warm: f32,
    t_cold: f32,
    p_ann_mm: f32,
    coastal_current_c: f32,
) -> KoppenBiome {
    // Group E: Polar & High Alpine Ice / Tundra
    // Section 5.2 also guarantees extreme latitudes >= 75° or freezing summers become EF ice caps.
    if t_warm < 0.0 || (abs_lat_deg >= 74.0 && t_mean < -6.0) {
        return KoppenBiome::EF;
    }
    if t_warm < 10.0 {
        return KoppenBiome::ET;
    }

    // Group B: Arid & Semi-Arid (Köppen aridity threshold scales with temperature).
    let p_thresh = (20.0 * t_mean.max(0.0) + 280.0).max(260.0);
    if p_ann_mm < p_thresh * 0.52 {
        return if t_mean >= 18.0 {
            KoppenBiome::BWh
        } else {
            KoppenBiome::BWk
        };
    }
    if p_ann_mm < p_thresh {
        return if t_mean >= 18.0 {
            KoppenBiome::BSh
        } else {
            KoppenBiome::BSk
        };
    }

    // Group A: Tropical (coldest month >= 18°C)
    if t_cold >= 18.0 {
        if p_ann_mm >= 1700.0 && abs_lat_deg < 15.0 {
            return KoppenBiome::Af;
        }
        if p_ann_mm >= 1200.0 {
            return KoppenBiome::Am;
        }
        return KoppenBiome::Aw;
    }

    // Group C: Temperate (coldest month >= -3°C)
    if t_cold >= -3.0 {
        // Mediterranean (Csa): dry-summer western coastal mid-latitudes (30°..44°, cooler current, moderate rain).
        if (28.0..=45.0).contains(&abs_lat_deg) && coastal_current_c <= 0.2 && p_ann_mm < 820.0 {
            return KoppenBiome::Csa;
        }
        if t_warm >= 22.0 {
            return KoppenBiome::Cfa;
        }
        return KoppenBiome::Cfb;
    }

    // Group D: Continental / Subarctic (coldest month < -3°C)
    if t_warm >= 22.0 {
        KoppenBiome::Dfa
    } else if t_mean >= 1.5 {
        KoppenBiome::Dfb
    } else {
        KoppenBiome::Dfc
    }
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
            assert!(world.physical.biome[i] <= KoppenBiome::EF as u8);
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
}
