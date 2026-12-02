//! Top-level world data model using Structure-of-Arrays (SoA) layout and
//! non-destructive simulation dependency DAG (ARCHITECTURE.md §3 & §4).

use crate::climate::{ClimateConfig, ClimateDiagnostics, simulate_climate};
use crate::geography::{MapLabel, extract_physical_labels};
use crate::hydrology::{
    HydrologyConfig, HydrologyData, adjust_rivers_for_subdivided_surface, run_hydrology_pass_1,
    run_hydrology_pass_2,
};
use crate::overrides::{OverrideLayer, PaintBrushTool};
use crate::sphere::{Icosphere, NO_NEIGHBOR, vec3_to_lat_lon_deg};
use crate::tectonics::{
    MAX_ELEVATION_M, MIN_ELEVATION_M, TectonicConfig, TectonicState, WilsonStatus, WorldStartMode,
    initialize_tectonics, step_tectonics,
};
use glam::Vec3;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Default live simulation subdivision level (`163,842` vertices, ~52 km spacing).
pub const DEFAULT_SUBDIVISION_LEVEL: u8 = 7;

/// Optional high-resolution subdivision level (`655,362` vertices, ~26 km spacing, frozen tectonics).
pub const HIGH_RES_SUBDIVISION_LEVEL: u8 = 8;

/// Optional ultra-resolution finalize subdivision level (`2,621,442` vertices, ~13 km spacing, frozen tectonics).
pub const MAX_SUBDIVISION_LEVEL: u8 = 9;

/// Backend tectonic warmup steps for `WorldStartMode::Mature60Myr` (`24 * 2.5 Myr = 60 Myr`).
pub const MATURE_WARMUP_STEPS: u32 = 24;
pub const MATURE_WARMUP_DT_MYR: f32 = 2.5;

/// Top-level container for a Lithosphere world.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct World {
    pub seed: u64,
    pub physical: PhysicalPlanet,
    pub tectonics: TectonicState,
    /// Preserved procedural tectonic base elevation (never destructively overwritten by overrides or erosion).
    pub tectonic_elevation: Vec<f32>,
    pub overrides: OverrideLayer,
    pub climate_config: ClimateConfig,
    pub climate_diag: ClimateDiagnostics,
    pub hydrology_config: HydrologyConfig,
    pub hydrology: HydrologyData,
    /// Deterministic geographic feature labels (Oceans, Continents, Seas/Lakes, Major Rivers).
    pub labels: Vec<MapLabel>,
    /// `None` when Uninhabited / Physical Only (populated in Phase 6).
    pub political: Option<PoliticalLayer>,
}

impl World {
    /// Creates a new deterministic world at the default Level-7 resolution and runs
    /// the full Phase 4 physical DAG (Tectonics -> Overrides -> Hydrology 1 -> Climate -> Hydrology 2).
    pub fn new(seed: u64) -> Self {
        Self::with_level_and_config(seed, DEFAULT_SUBDIVISION_LEVEL, TectonicConfig::default())
    }

    /// Creates a new deterministic world at Level-7 resolution with custom tectonic parameters.
    pub fn with_config(seed: u64, config: TectonicConfig) -> Self {
        Self::with_level_and_config(seed, DEFAULT_SUBDIVISION_LEVEL, config)
    }

    /// Creates a new deterministic world at the specified icosphere subdivision level.
    pub fn with_level(seed: u64, level: u8) -> Self {
        Self::with_level_and_config(seed, level, TectonicConfig::default())
    }

    /// Creates a new deterministic world at the given subdivision level and tectonic configuration.
    pub fn with_level_and_config(seed: u64, level: u8, config: TectonicConfig) -> Self {
        Self::with_level_and_config_progress(seed, level, config, |_, _| {})
    }

    /// Creates a new deterministic world while streaming progress `(completed_steps, total_steps)`
    /// during the optional 60 Myr mature backend tectonic warmup.
    pub fn with_level_and_config_progress<F>(
        seed: u64,
        level: u8,
        config: TectonicConfig,
        on_progress: F,
    ) -> Self
    where
        F: FnMut(u32, u32),
    {
        Self::with_full_config_progress(
            seed,
            level,
            config,
            ClimateConfig::default(),
            HydrologyConfig::default(),
            on_progress,
        )
    }

    /// Creates a new deterministic world with full tectonics, climate, and hydrology configs,
    /// streaming `(completed_steps, total_steps)` during the 60 Myr mature tectonic warmup
    /// and running Climate + Hydrology strictly once at the end.
    pub fn with_full_config_progress<F>(
        seed: u64,
        level: u8,
        config: TectonicConfig,
        climate_config: ClimateConfig,
        hydrology_config: HydrologyConfig,
        mut on_progress: F,
    ) -> Self
    where
        F: FnMut(u32, u32),
    {
        let mut physical = PhysicalPlanet::new(level, seed);
        let mut tectonics = initialize_tectonics(&mut physical, seed, config);

        // In Mature mode, advance 60 Myr of gentle pure-tectonics ticks (24 * 2.5 Myr)
        // before running Climate + Hydrology once — matching manual Play quality out of the box!
        if config.start_mode == WorldStartMode::Mature60Myr {
            for step_idx in 0..MATURE_WARMUP_STEPS {
                step_tectonics(&mut physical, &mut tectonics, seed, MATURE_WARMUP_DT_MYR);
                on_progress(step_idx + 1, MATURE_WARMUP_STEPS);
            }
        }

        let tectonic_elevation = physical.elevation.clone();
        let vertex_count = physical.positions.len();

        let mut world = Self {
            seed,
            physical,
            tectonics,
            tectonic_elevation,
            overrides: OverrideLayer::new(vertex_count),
            climate_config,
            climate_diag: ClimateDiagnostics::default(),
            hydrology_config,
            hydrology: HydrologyData::default(),
            labels: Vec::new(),
            political: None,
        };
        world.rebuild_surface_and_hydrology();
        world
    }

    /// Advances force-driven plate tectonics by `dt_myr` million years, then updates
    /// surface overrides + climate + hydrology cleanly downstream.
    pub fn step_tectonics(&mut self, dt_myr: f32) {
        if self.tectonics.frozen {
            self.tectonics.status = WilsonStatus::Frozen;
            return;
        }
        // Step tectonics directly on the clean procedural tectonic elevation!
        self.physical.elevation.copy_from_slice(&self.tectonic_elevation);
        step_tectonics(&mut self.physical, &mut self.tectonics, self.seed, dt_myr);
        self.tectonic_elevation.copy_from_slice(&self.physical.elevation);

        // Re-apply overrides non-destructively & refresh climate + hydrology.
        self.rebuild_surface_and_hydrology();
    }

    /// Applies an interactive hybrid paint brush stamp into `OverrideLayer` without touching
    /// `tectonic_elevation`, immediately updating rendered `physical.elevation` for responsive painting.
    pub fn apply_brush_stamp(
        &mut self,
        center: Vec3,
        tool: PaintBrushTool,
        radius_rad: f32,
        strength: f32,
        flatten_target_m: f32,
    ) -> bool {
        let changed = self.overrides.apply_brush_stamp(
            &self.physical,
            &self.tectonic_elevation,
            center,
            tool,
            radius_rad,
            strength,
            flatten_target_m,
        );
        if changed {
            self.compose_effective_elevation(true);
        }
        changed
    }

    /// Re-runs the full downstream physical DAG starting from `Overrides`:
    /// `Overrides -> Hydrology Pass 1 (Base Erosion) -> Climate & Biomes -> Hydrology Pass 2 (Flux, Lakes & Vector Rivers)`.
    pub fn rebuild_surface_and_hydrology(&mut self) {
        let n = self.physical.positions.len();
        self.overrides.resize(n);
        self.compose_effective_elevation(false);

        // Pass 1: Depression fill & base Stream Power erosion (respecting locked cells).
        let pass1_deltas = run_hydrology_pass_1(
            &mut self.physical,
            &self.overrides.locked_cells,
            self.hydrology_config,
        );

        // Climate: 6-band winds, ocean gyres, temperature, orographic rain, Köppen biomes.
        self.climate_diag = simulate_climate(&mut self.physical, self.climate_config);

        // Pass 2: Rainfall-weighted flux, lakes, valley polish & meandering vector rivers.
        self.hydrology = run_hydrology_pass_2(
            &mut self.physical,
            &self.overrides.locked_cells,
            self.seed,
            self.hydrology_config,
            pass1_deltas,
        );

        // Extract deterministic geographic feature labels (Oceans, Continents, Lakes, Major Rivers).
        self.labels = extract_physical_labels(
            &self.physical,
            &self.hydrology,
            self.hydrology_config.sea_level_offset_m,
            self.seed,
        );
    }

    /// Composes `physical.elevation = tectonic_elevation + overrides.elevation_deltas (+ optional erosion_deltas)`.
    fn compose_effective_elevation(&mut self, include_existing_erosion: bool) {
        let n = self.physical.positions.len();
        for i in 0..n {
            let base = self.tectonic_elevation[i];
            let user_d = self.overrides.elevation_deltas.get(i).copied().unwrap_or(0.0);
            let erod_d = if include_existing_erosion {
                self.hydrology.erosion_deltas.get(i).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            self.physical.elevation[i] = (base + user_d + erod_d).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
        }
    }

    /// Subdivides the planet by one icosphere level (up to `MAX_SUBDIVISION_LEVEL = 9`:
    /// L7 `163k` -> L8 `655k` -> L9 `2.62M` vertices), freezing tectonics, applying Loop
    /// smoothing + scale-aware coherent topographic detail, preserving existing rivers
    /// adjusted onto the new coastlines, and refreshing Climate, Hydrology & Labels.
    ///
    /// Returns `true` if subdivision occurred (`false` if already >= `MAX_SUBDIVISION_LEVEL`).
    pub fn subdivide_to_high_res(&mut self) -> bool {
        if self.physical.level >= MAX_SUBDIVISION_LEVEL {
            return false;
        }
        let target_level = self.physical.level + 1;

        // Preserve the exact pre-subdivision river network so subdividing refines
        // coastlines and lakes while keeping existing rivers intact (adjusted to the new shores!).
        let prev_rivers = self.hydrology.rivers.clone();

        // Freeze tectonics first so high-res levels stay crisp for sculpting, rivers & final export.
        self.tectonics.frozen = true;
        self.tectonics.status = WilsonStatus::Frozen;
        for plate in &mut self.tectonics.plates {
            plate.cells.clear();
            plate.cells.shrink_to_fit();
        }

        let old_len = self.physical.positions.len();
        let (next_pos, next_nbrs, next_tris, edge_parents) =
            Icosphere::subdivide_once(&self.physical.positions, &self.physical.triangles);
        let new_len = next_pos.len();
        debug_assert_eq!(old_len + edge_parents.len(), new_len);

        // Build edge -> opposite triangle vertices lookup for true Loop subdivision smoothing
        // (turns boxy Level-6 60° hex edges into smooth, sweeping natural coastlines!).
        let mut edge_opposites: std::collections::HashMap<(u32, u32), [u32; 2]> =
            std::collections::HashMap::with_capacity(edge_parents.len());
        for &[v0, v1, v2] in &self.physical.triangles {
            for (ea, eb, opp) in [(v0, v1, v2), (v1, v2, v0), (v2, v0, v1)] {
                let key = if ea < eb { (ea, eb) } else { (eb, ea) };
                edge_opposites
                    .entry(key)
                    .and_modify(|pair| pair[1] = opp)
                    .or_insert([opp, opp]);
            }
        }

        // Step A: Gentle Loop vertex relaxation on unlocked existing vertices + local relief measure.
        let mut next_tect_elev = Vec::with_capacity(new_len);
        let mut local_relief = Vec::with_capacity(new_len);
        for i in 0..old_len {
            let z0 = self.tectonic_elevation[i];
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            let mut max_diff = 0.0_f32;
            for &nbr in &self.physical.neighbors[i] {
                if nbr != NO_NEIGHBOR {
                    let zn = self.tectonic_elevation[nbr as usize];
                    sum += zn;
                    cnt += 1.0;
                    max_diff = max_diff.max((zn - z0).abs());
                }
            }
            let avg_nbr = if cnt > 0.0 { sum / cnt } else { z0 };
            let smooth_z = if self.overrides.locked_cells[i] {
                z0
            } else {
                // Smooth Loop relaxation rounds coarse L6 polygon corners without flattening peaks.
                (z0 * 0.72 + avg_nbr * 0.28).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M)
            };
            next_tect_elev.push(smooth_z);
            local_relief.push(max_diff);
        }

        let mut next_deltas = Vec::with_capacity(new_len);
        next_deltas.extend_from_slice(&self.overrides.elevation_deltas);

        let mut next_locked = Vec::with_capacity(new_len);
        next_locked.extend_from_slice(&self.overrides.locked_cells);

        let mut next_plate_id = Vec::with_capacity(new_len);
        next_plate_id.extend_from_slice(&self.physical.plate_id);

        let mut next_crust_type = Vec::with_capacity(new_len);
        next_crust_type.extend_from_slice(&self.physical.crust_type);

        let mut next_crust_age = Vec::with_capacity(new_len);
        next_crust_age.extend_from_slice(&self.physical.crust_age);

        // Step B: Loop edge stencil (`3/8*(a+b) + 1/8*(opp1+opp2)`) for every new midpoint vertex.
        for &(a, b) in &edge_parents {
            let ia = a as usize;
            let ib = b as usize;
            let za = self.tectonic_elevation[ia];
            let zb = self.tectonic_elevation[ib];
            let relief = (za - zb).abs();
            let locked_mid = self.overrides.locked_cells[ia] && self.overrides.locked_cells[ib];

            let mid_z = if locked_mid {
                0.5 * (za + zb)
            } else {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&[opp1, opp2]) = edge_opposites.get(&key) {
                    let z1 = self.tectonic_elevation[opp1 as usize];
                    let z2 = self.tectonic_elevation[opp2 as usize];
                    (0.375 * (za + zb) + 0.125 * (z1 + z2)).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M)
                } else {
                    0.5 * (za + zb)
                }
            };

            next_tect_elev.push(mid_z);
            local_relief.push(relief);
            next_deltas.push(0.5 * (self.overrides.elevation_deltas[ia] + self.overrides.elevation_deltas[ib]));
            next_locked.push(locked_mid);
            next_plate_id.push(self.physical.plate_id[ia]);
            next_crust_type.push(if mid_z > 0.0 {
                CrustType::Continental
            } else {
                self.physical.crust_type[ia]
            });
            next_crust_age.push(0.5 * (self.physical.crust_age[ia] + self.physical.crust_age[ib]));
        }
        // Release edge lookup table early to keep peak RAM lower during L8 -> L9 subdivision.
        drop(edge_opposites);

        // Step C: Apply ONE continuous, geographically modulated coherent 3D fBm detail field
        // across ALL unlocked vertices (zero alternating saw-tooth spikes!):
        // - Equatorial / low-latitude passive coasts stay predominantly smooth & sweeping
        //   (with regional variation so some stretches have gentle bays/headlands).
        // - High-latitude fjord zones (|lat| > 47°) and steep active mountain coasts gain natural
        //   multi-vertex rocky indentation.
        // - Higher levels (L8, L9) double spatial frequency and taper amplitude so shorelines
        //   grow crisper and smoother rather than noisier.
        let level_steps = (target_level as i32 - 7).max(0);
        let freq_mult = 2.0_f32.powi(level_steps);
        let amp_scale = 0.54_f32.powi(level_steps);
        let detail_seed =
            self.seed ^ 0x47E7_7777_9E37_79B9 ^ ((target_level as u64).wrapping_mul(0x9E37_79B9));
        let region_seed = self.seed ^ 0xA1B2_C3D4_E5F6_0123;
        for i in 0..new_len {
            if next_locked[i] {
                continue;
            }
            let p = next_pos[i];
            let abs_lat_norm = p.y.clamp(-1.0, 1.0).asin().abs() / std::f32::consts::FRAC_PI_2;
            let region_var = 0.5 + 0.5 * coherent_sphere_fbm(p, 4.8, region_seed);
            let fjord_lat = ((abs_lat_norm - 0.52) / 0.34).clamp(0.0, 1.0);
            let steepness = ((local_relief[i] - 420.0) / 1450.0).clamp(0.0, 1.0);

            let roughness =
                (0.08 + 0.32 * region_var * region_var + 0.42 * fjord_lat + 0.26 * steepness)
                    .clamp(0.08, 1.0);
            let detail_wave = coherent_sphere_fbm(p, 26.0 * freq_mult, detail_seed) * 0.68
                + coherent_sphere_fbm(p, 48.0 * freq_mult, detail_seed ^ 0x55AA_9933) * 0.32;
            let amp = (local_relief[i] * 0.075 + 42.0).min(135.0) * roughness * amp_scale;

            let refined = (next_tect_elev[i] + detail_wave * amp).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
            next_tect_elev[i] = refined;
            if refined > 0.0 {
                next_crust_type[i] = CrustType::Continental;
            }
        }

        self.physical.level += 1;
        self.physical.positions = next_pos;
        self.physical.neighbors = next_nbrs;
        self.physical.triangles = next_tris;
        self.physical.plate_id = next_plate_id;
        self.physical.crust_type = next_crust_type;
        self.physical.crust_age = next_crust_age;
        self.physical.elevation = next_tect_elev.clone();
        self.physical.flow_dir = vec![NO_NEIGHBOR; new_len];
        self.physical.flux = vec![0.0; new_len];
        self.physical.temperature = vec![0.0; new_len];
        self.physical.rainfall = vec![0.0; new_len];
        self.physical.wind = vec![Vec3::ZERO; new_len];
        self.physical.biome = vec![0; new_len];

        self.tectonic_elevation = next_tect_elev;
        self.overrides.elevation_deltas = next_deltas;
        self.overrides.locked_cells = next_locked;

        self.rebuild_surface_and_hydrology();

        // Adapt & preserve the Level-6 rivers onto the new smooth Level-7 coastlines and lakes
        // instead of discarding them for a freshly routed Level-7 river network.
        if !prev_rivers.is_empty() {
            self.hydrology.rivers = adjust_rivers_for_subdivided_surface(
                &prev_rivers,
                &self.physical,
                &self.physical.flow_dir,
                &self.hydrology.is_lake,
                &self.hydrology.lake_shore_sdf,
                self.hydrology_config.sea_level_offset_m,
            );
            self.labels = extract_physical_labels(
                &self.physical,
                &self.hydrology,
                self.hydrology_config.sea_level_offset_m,
                self.seed,
            );
        }
        true
    }

    /// Deterministically derives a new seed from the current seed using `ChaCha8Rng`.
    pub fn next_deterministic_seed(current_seed: u64) -> u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(current_seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        rng.random::<u64>()
    }
}

/// Smooth, isotropic 3D value-noise on the unit sphere in `[-1, 1]` for organic Level-7 coastlines
/// (spatially coherent across neighboring vertices so coasts curve naturally without saw-tooth spikes).
fn coherent_sphere_fbm(p: Vec3, freq: f32, seed: u64) -> f32 {
    let q = p * freq;
    let ix = q.x.floor() as i32;
    let iy = q.y.floor() as i32;
    let iz = q.z.floor() as i32;
    let fx = q.x - ix as f32;
    let fy = q.y - iy as f32;
    let fz = q.z - iz as f32;
    // Quintic Hermite fade curve (`6t^5 - 15t^4 + 10t^3`) for C2-continuous smooth gradients.
    let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let w = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);

    let hash3 = |x: i32, y: i32, z: i32| -> f32 {
        let mut h = seed
            ^ (x as i64 as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
            ^ (y as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (z as i64 as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        ((h >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * u;
    let x10 = c010 + (c110 - c010) * u;
    let x01 = c001 + (c101 - c001) * u;
    let x11 = c011 + (c111 - c011) * u;
    let y0 = x00 + (x10 - x00) * v;
    let y1 = x01 + (x11 - x01) * v;
    y0 + (y1 - y0) * w
}

/// Oceanic vs. continental crust classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrustType {
    Oceanic,
    Continental,
}

/// Structure-of-Arrays (SoA) physical planet representation on a subdivided icosphere.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalPlanet {
    pub level: u8,
    pub age_myr: f32,
    pub positions: Vec<Vec3>,
    pub neighbors: Vec<[u32; 6]>,
    pub triangles: Vec<[u32; 3]>,

    // Tectonic & Elevation fields
    pub plate_id: Vec<u16>,
    pub crust_type: Vec<CrustType>,
    pub crust_age: Vec<f32>,
    pub elevation: Vec<f32>,

    // Hydrology & Climate fields
    pub flow_dir: Vec<u32>,
    pub flux: Vec<f32>,
    pub temperature: Vec<f32>,
    pub rainfall: Vec<f32>,
    pub wind: Vec<Vec3>,
    pub biome: Vec<u8>,
}

impl PhysicalPlanet {
    /// Allocates a clean SoA physical planet on a subdivided icosphere of the given `level`.
    pub fn new(level: u8, _seed: u64) -> Self {
        let ico = Icosphere::new(level);
        let n = ico.positions.len();

        let temperature = ico
            .positions
            .iter()
            .map(|&p| {
                let (lat_deg, _) = vec3_to_lat_lon_deg(p);
                28.0 - 0.65 * lat_deg.abs()
            })
            .collect();

        Self {
            level,
            age_myr: 0.0,
            positions: ico.positions,
            neighbors: ico.neighbors,
            triangles: ico.triangles,
            plate_id: vec![0; n],
            crust_type: vec![CrustType::Oceanic; n],
            crust_age: vec![0.0; n],
            elevation: vec![0.0; n],
            flow_dir: vec![NO_NEIGHBOR; n],
            flux: vec![0.0; n],
            temperature,
            rainfall: vec![0.0; n],
            wind: vec![Vec3::ZERO; n],
            biome: vec![0; n],
        }
    }

    /// Finds the nearest spherical mesh vertex index to a unit surface direction.
    pub fn nearest_vertex(&self, dir: Vec3) -> u32 {
        let target = dir.normalize_or_zero();
        if target.length_squared() == 0.0 || self.positions.is_empty() {
            return 0;
        }

        let base_count = self.positions.len().min(12);
        let mut current: u32 = 0;
        let mut best_dot = self.positions[0].dot(target);
        for i in 1..base_count {
            let d = self.positions[i].dot(target);
            if d > best_dot {
                best_dot = d;
                current = i as u32;
            }
        }

        loop {
            let mut improved = false;
            let mut next_vertex = current;
            for &nbr in &self.neighbors[current as usize] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let d = self.positions[nbr as usize].dot(target);
                if d > best_dot {
                    best_dot = d;
                    next_vertex = nbr;
                    improved = true;
                }
            }
            if !improved {
                return current;
            }
            current = next_vertex;
        }
    }
}

/// Placeholder for optional human geography layer (implemented in Phase 6).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PoliticalLayer {
    pub era: PoliticalEra,
    pub max_countries: u16,
}

/// Historical era presets defined in Section 5.1.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoliticalEra {
    #[default]
    Uninhabited,
    AncientKingdoms,
    Colonial,
    Modern,
}

impl PoliticalEra {
    pub const fn default_max_countries(self) -> u16 {
        match self {
            Self::Uninhabited => 0,
            Self::AncientKingdoms => 60,
            Self::Colonial => 90,
            Self::Modern => 195,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Uninhabited => "Uninhabited (Physical Only)",
            Self::AncientKingdoms => "Ancient / Kingdoms",
            Self::Colonial => "Colonial Era",
            Self::Modern => "Modern",
        }
    }
}

/// Dirty-stage tracking for the simulation dependency DAG.
#[derive(Debug, Clone, Copy, Default)]
pub struct DirtyStages {
    pub tectonics: bool,
    pub overrides: bool,
    pub hydrology_base: bool,
    pub climate: bool,
    pub hydrology_flux: bool,
    pub political: bool,
    pub gpu_mesh: bool,
}

impl DirtyStages {
    pub fn all_clean() -> Self {
        Self::default()
    }

    pub fn mark_tectonics_dirty(&mut self) {
        self.tectonics = true;
        self.overrides = true;
        self.hydrology_base = true;
        self.climate = true;
        self.hydrology_flux = true;
        self.political = true;
        self.gpu_mesh = true;
    }

    pub fn mark_overrides_dirty(&mut self) {
        self.overrides = true;
        self.hydrology_base = true;
        self.climate = true;
        self.hydrology_flux = true;
        self.political = true;
        self.gpu_mesh = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_initializes_default_level_7_mature_soa_consistently() {
        let world = World::new(42);
        let n = world.physical.positions.len();
        assert_eq!(world.physical.level, DEFAULT_SUBDIVISION_LEVEL);
        assert_eq!(n, 163_842);
        assert!(
            (world.physical.age_myr - 60.0).abs() < 1e-2,
            "Expected 60 Myr mature tectonic warmup, got {} Myr",
            world.physical.age_myr
        );
        assert_eq!(world.physical.neighbors.len(), n);
        assert_eq!(world.physical.elevation.len(), n);
        assert_eq!(world.physical.plate_id.len(), n);
        assert_eq!(world.physical.temperature.len(), n);
        assert_eq!(world.physical.rainfall.len(), n);
        assert_eq!(world.physical.biome.len(), n);
        assert_eq!(world.overrides.elevation_deltas.len(), n);
        assert!(world.political.is_none());
    }

    #[test]
    fn hybrid_brush_overrides_are_non_destructive() {
        let mut world = World::with_level_and_config(1234, 4, TectonicConfig::fresh());
        let original_tect = world.tectonic_elevation.clone();

        let target = world.physical.positions[0];
        let changed = world.apply_brush_stamp(target, PaintBrushTool::Raise, 0.25, 0.8, 0.0);
        assert!(changed);
        // Underlying tectonic elevation is NEVER mutated destructively!
        assert_eq!(world.tectonic_elevation, original_tect);
        assert!(world.overrides.edited_cell_count() > 0);
        assert!(world.physical.elevation[0] > original_tect[0]);

        world.overrides.clear_terrain_edits();
        world.rebuild_surface_and_hydrology();
        assert_eq!(world.overrides.edited_cell_count(), 0);
    }

    #[test]
    fn subdivide_to_high_res_progresses_l6_to_l7_to_l8() {
        let mut world = World::with_level_and_config(5678, 6, TectonicConfig::fresh());
        assert_eq!(world.physical.positions.len(), 40_962);
        let prev_river_count = world.hydrology.rivers.len();
        assert!(prev_river_count > 0);

        assert!(world.subdivide_to_high_res());
        assert_eq!(world.physical.level, 7);
        assert_eq!(world.physical.positions.len(), 163_842);
        assert_eq!(world.physical.triangles.len(), 327_680);
        assert_eq!(world.overrides.elevation_deltas.len(), 163_842);
        assert!(world.tectonics.frozen);
        // Rivers are preserved and adjusted to Level-7 shorelines rather than regenerated from scratch.
        assert!(world.hydrology.rivers.len() <= prev_river_count);
        assert!(world.hydrology.rivers.len() >= prev_river_count * 7 / 10);

        let l7_rivers = world.hydrology.rivers.len();
        assert!(world.subdivide_to_high_res());
        assert_eq!(world.physical.level, 8);
        assert_eq!(world.physical.positions.len(), 655_362);
        assert_eq!(world.physical.triangles.len(), 1_310_720);
        assert_eq!(world.overrides.elevation_deltas.len(), 655_362);
        assert!(world.hydrology.rivers.len() >= l7_rivers * 7 / 10);
    }

    #[test]
    fn seed_derivation_is_deterministic() {
        let a = World::next_deterministic_seed(12345);
        let b = World::next_deterministic_seed(12345);
        assert_eq!(a, b);
        assert_ne!(a, 12345);
    }
}
