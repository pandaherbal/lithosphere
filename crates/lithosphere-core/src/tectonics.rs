//! Force-driven spherical plate tectonics & Wilson-cycle simulation.
//!
//! Physics summary (ARCHITECTURE.md §4.1):
//! 1. Initializes 12–24 plates (default 18: 7–8 major + 10–11 minor) via noise-perturbed
//!    spherical Voronoi with ~65–70% oceanic crust and ~30–35% continental crust.
//! 2. Computes each plate's Euler rotation vector from **Ridge Push** (away from young
//!    divergent boundaries) and **Slab Pull** (toward subduction zones with old oceanic crust,
//!    `crust_age > 50 Myr`), then projects onto a strict **No-Net-Rotation (NNR)** frame
//!    (`sum(area_i * omega_i) == 0`).
//! 3. Uses **Lagrangian rigid-body quaternion advection** (`plate.total_rot: Quat` + per-plate
//!    reference crust buffer) so continents drift smoothly as rigid spherical shells without
//!    numerical smearing, straight-line extrusion streaks, or sub-cell stalling:
//!    - Oceanic vs. Continental subduction (oceanic slab consumed + deep trench + coastal mountain arc)
//!    - Oceanic vs. Oceanic subduction (older oceanic consumed + trench + volcanic island arc)
//!    - Continental vs. Continental collision (Himalayan mountain belt + velocity damping -> suturing)
//!    - Divergent gap birth (fresh `0 Myr` oceanic crust at mid-ocean ridge height + `sqrt(age)` cooling)
//!    - Supercontinent rifting (noise-perturbed rift splitting merged continents to complete the Wilson cycle)
//!    - Fixed mantle hotspots raising drifting volcanic island chains & continental plateaus.

use crate::sphere::{NO_NEIGHBOR, vec3_to_lat_lon_deg};
use crate::world::{CrustType, PhysicalPlanet};
use glam::{Quat, Vec3};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;

/// Physical elevation bounds from ARCHITECTURE.md §3.
pub const MIN_ELEVATION_M: f32 = -11_000.0;
pub const MAX_ELEVATION_M: f32 = 9_000.0;

/// Occupancy tag for a cell inside a plate's local reference-frame crust grid.
const CELL_EMPTY: u8 = 0;
const CELL_OCEANIC: u8 = 1;
const CELL_CONTINENTAL: u8 = 2;

/// Compact per-cell crust record living in a plate's rigid body reference frame (8 bytes).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PlateCell {
    /// `0` = unoccupied (outside plate or subducted), `1` = Oceanic, `2` = Continental.
    pub kind: u8,
    /// Crust age stored in tenths of a Myr (`0 ..= 6553.5 Myr`).
    pub age_tenths: u16,
    /// Surface elevation in meters (`-11000.0 .. +9000.0`).
    pub elevation: f32,
}

impl PlateCell {
    #[inline]
    pub fn empty() -> Self {
        Self {
            kind: CELL_EMPTY,
            age_tenths: 0,
            elevation: 0.0,
        }
    }

    #[inline]
    pub fn new(crust: CrustType, age_myr: f32, elevation: f32) -> Self {
        Self {
            kind: match crust {
                CrustType::Oceanic => CELL_OCEANIC,
                CrustType::Continental => CELL_CONTINENTAL,
            },
            age_tenths: (age_myr.clamp(0.0, 6500.0) * 10.0).round() as u16,
            elevation: elevation.clamp(MIN_ELEVATION_M, MAX_ELEVATION_M),
        }
    }

    #[inline]
    pub fn is_occupied(self) -> bool {
        self.kind != CELL_EMPTY
    }

    #[inline]
    pub fn crust_type(self) -> CrustType {
        if self.kind == CELL_CONTINENTAL {
            CrustType::Continental
        } else {
            CrustType::Oceanic
        }
    }

    #[inline]
    pub fn age_myr(self) -> f32 {
        self.age_tenths as f32 * 0.1
    }

    #[inline]
    pub fn set_age_myr(&mut self, age_myr: f32) {
        self.age_tenths = (age_myr.clamp(0.0, 6500.0) * 10.0).round() as u16;
    }
}

/// Live Wilson-cycle status badge displayed in the Tectonics Playback Bar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WilsonStatus {
    #[default]
    NnrActive,
    Suturing,
    Rifting,
    Frozen,
}

impl WilsonStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::NnrActive => "NNR Active",
            Self::Suturing => "Suturing",
            Self::Rifting => "Rifting",
            Self::Frozen => "Frozen",
        }
    }
}

/// Starting geological history mode when generating or randomizing a planet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldStartMode {
    /// Starts fresh at `0.0 Myr` with dispersed proto-continents (instant seed browsing).
    #[default]
    Fresh0Myr,
    /// Starts from the exact same dispersed continents as `Fresh (0 Myr)` and pre-simulates
    /// `60 Myr` of gentle tectonic drift in the backend so realistic mountain ranges, trenches,
    /// and volcanic arcs are already formed out of the box.
    Mature60Myr,
}

impl WorldStartMode {
    pub const ALL: [Self; 2] = [Self::Fresh0Myr, Self::Mature60Myr];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Fresh0Myr => "Fresh (0 Myr)",
            Self::Mature60Myr => "Mature (60 Myr)",
        }
    }
}

/// User-configurable tectonics generation and stepping parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TectonicConfig {
    /// Target initial number of plates (12..=24, default 18: 7–8 major, ~10–11 minor).
    pub plate_count: u8,
    /// Target initial fraction of planetary surface covered by continental crust (0.20..=0.50).
    pub continental_ratio: f32,
    /// Simulation time step per tick in millions of years (0.5..=5.0 Myr, default 2.0 Myr).
    pub dt_myr: f32,
    /// Starting tectonic history (`Fresh0Myr` default or `Mature60Myr`).
    #[serde(default)]
    pub start_mode: WorldStartMode,
}

impl Default for TectonicConfig {
    fn default() -> Self {
        Self {
            plate_count: 18,
            continental_ratio: 0.32,
            dt_myr: 2.0,
            start_mode: WorldStartMode::Fresh0Myr,
        }
    }
}

impl TectonicConfig {
    /// Returns default tectonics starting fresh at `0.0 Myr` without backend warmup.
    pub fn fresh() -> Self {
        Self {
            start_mode: WorldStartMode::Fresh0Myr,
            ..Self::default()
        }
    }

    /// Returns default tectonics with `60 Myr` of gentle backend tectonic warmup.
    pub fn mature() -> Self {
        Self {
            start_mode: WorldStartMode::Mature60Myr,
            ..Self::default()
        }
    }
}

/// Individual rigid lithospheric plate driven by ridge push, slab pull, and mantle convection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicPlate {
    pub id: u16,
    /// Current world-space centroid direction on the unit sphere.
    pub center: Vec3,
    /// Bounding spherical cap cosine (`dot(p, center) >= cos_bound` for all occupied cells).
    pub cos_bound: f32,
    /// Accumulated rigid-body rotation from this plate's reference frame to current world space.
    pub total_rot: Quat,
    /// Current Euler rotation velocity vector in radians per Myr (`v = omega x r`).
    pub omega: Vec3,
    /// Deterministic background mantle-convection torque bias (prevents t=0 stagnation).
    pub mantle_bias: Vec3,
    /// True for the 7–8 major plates.
    pub is_major: bool,
    /// Current area measured in icosphere vertices.
    pub cell_count: u32,
    /// Number of continental vertices belonging to this plate.
    pub continental_cells: u32,
    /// Collision velocity damping accumulated during continent-continent convergence.
    pub collision_damping: f32,
    /// Elapsed Myr this plate has exceeded the supercontinent continental-mass threshold.
    pub supercontinent_age_myr: f32,
    /// Stable normalized hue seed in `[0, 1]` for Scientific Plate visualization.
    pub color_seed: f32,
    /// Per-vertex crust buffer in this plate's local reference frame (`len == planet.positions.len()`).
    pub cells: Vec<PlateCell>,
}

/// Fixed deep-mantle thermal plume producing volcanic island chains or continental plateaus.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MantleHotspot {
    pub position: Vec3,
    pub radius_rad: f32,
    pub strength_m_per_myr: f32,
}

/// Geological archetype of a tracked volcanic mountain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolcanoKind {
    /// Steep conical subduction/rift peak (Mt. Fuji, Cotopaxi, Kilimanjaro, Rainier).
    Stratovolcano,
    /// Broad towering oceanic hotspot dome (Mauna Kea, Tenerife).
    ShieldVolcano,
    /// Collapsed continental supervolcano with raised rim and central crater basin (Yellowstone, Toba).
    Caldera,
}

impl VolcanoKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Stratovolcano => "Stratovolcano",
            Self::ShieldVolcano => "Shield Volcano",
            Self::Caldera => "Caldera",
        }
    }
}

/// Activity state of a tracked volcano (drifting off a hotspot/arc turns it Dormant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolcanoActivity {
    Active,
    Dormant,
}

/// A tracked volcanic mountain riding on a tectonic plate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Volcano {
    pub pos: Vec3,
    pub plate_id: u16,
    pub kind: VolcanoKind,
    pub activity: VolcanoActivity,
    pub peak_elevation_m: f32,
}

/// Persistent tectonic simulation state stored alongside `PhysicalPlanet`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicState {
    pub config: TectonicConfig,
    pub plates: Vec<TectonicPlate>,
    pub hotspots: Vec<MantleHotspot>,
    /// Tracked stratovolcanoes, shield volcanoes, and supervolcano calderas.
    #[serde(default)]
    pub volcanoes: Vec<Volcano>,
    pub status: WilsonStatus,
    pub frozen: bool,
    pub next_plate_id: u16,
    pub suture_events: u32,
    pub rift_events: u32,
    /// Persistent collision counter between ordered pairs `(min_id, max_id)` for suturing.
    /// Uses `BTreeMap` for strictly deterministic iteration order across runs.
    pub pair_collision_myr: BTreeMap<(u16, u16), f32>,
    /// Cooldown timer (Myr) keeping `Suturing` or `Rifting` badge visible briefly after an event.
    status_hold_myr: f32,
    step_counter: u64,
}

impl Default for TectonicState {
    fn default() -> Self {
        Self {
            config: TectonicConfig::default(),
            plates: Vec::new(),
            hotspots: Vec::new(),
            volcanoes: Vec::new(),
            status: WilsonStatus::NnrActive,
            frozen: false,
            next_plate_id: 0,
            suture_events: 0,
            rift_events: 0,
            pair_collision_myr: BTreeMap::new(),
            status_hold_myr: 0.0,
            step_counter: 0,
        }
    }
}

impl TectonicState {
    /// Returns the active plate count (plates currently owning at least 1 cell).
    pub fn active_plate_count(&self) -> usize {
        self.plates.iter().filter(|p| p.cell_count > 0).count()
    }

    /// Computes area-weighted net angular velocity `sum(area_i * omega_i)` across all active plates.
    /// Under strict No-Net-Rotation (NNR), this vector's magnitude must be ~0.
    pub fn net_angular_momentum(&self) -> Vec3 {
        self.plates
            .iter()
            .fold(Vec3::ZERO, |acc, p| acc + p.omega * (p.cell_count as f32))
    }

    /// Looks up a plate's stable normalized color seed (`0.0..1.0`) by `plate_id`.
    pub fn plate_color_lookup(&self) -> HashMap<u16, f32> {
        self.plates.iter().map(|p| (p.id, p.color_seed)).collect()
    }
}

/// Initializes a complete tectonic world on `planet` deterministically from `seed` and `config`.
pub fn initialize_tectonics(
    planet: &mut PhysicalPlanet,
    seed: u64,
    config: TectonicConfig,
) -> TectonicState {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x7EC7_01C5_9E37_79B9);
    let plate_count = config.plate_count.clamp(8, 32) as usize;
    let major_count = (plate_count * 4 / 10).clamp(4, 8);
    let n = planet.positions.len();

    // 1. Seed plate centers with Fibonacci-sphere distribution + deterministic jitter,
    //    and shuffle indices globally so major plates & continents span BOTH hemispheres evenly!
    let mut plates = Vec::with_capacity(plate_count);
    let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..plate_count {
        let y = 1.0 - (2.0 * (i as f32 + 0.5) / plate_count as f32);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * i as f32;
        let base_dir = Vec3::new(r * theta.cos(), y, r * theta.sin());
        let jitter = Vec3::new(
            rng.random_range(-0.32..=0.32),
            rng.random_range(-0.32..=0.32),
            rng.random_range(-0.32..=0.32),
        );
        let center = (base_dir + jitter).normalize_or(Vec3::Y);
        // Gentle geological mantle-convection torque bias (~1.5..4.0 cm/yr equivalent).
        let mantle_bias = Vec3::new(
            rng.random_range(-1.0..=1.0),
            rng.random_range(-1.0..=1.0),
            rng.random_range(-1.0..=1.0),
        )
        .normalize_or(Vec3::X)
            * rng.random_range(0.0014..=0.0042);

        let color_seed = ((i as f32) * 0.618_034 + rng.random_range(0.0..=0.08)).fract();
        plates.push(TectonicPlate {
            id: i as u16,
            center,
            cos_bound: -1.0,
            total_rot: Quat::IDENTITY,
            omega: Vec3::ZERO,
            mantle_bias,
            is_major: false,
            cell_count: 0,
            continental_cells: 0,
            collision_damping: 0.0,
            supercontinent_age_myr: 0.0,
            color_seed,
            cells: vec![PlateCell::empty(); n],
        });
    }

    // Build a deterministic hemisphere-balanced plate order (interleaving shuffled Northern and
    // Southern plates) so major plates and continental cratons never bunch strictly in one hemisphere!
    let mut north_indices: Vec<usize> = (0..plate_count)
        .filter(|&idx| plates[idx].center.y >= 0.0)
        .collect();
    let mut south_indices: Vec<usize> = (0..plate_count)
        .filter(|&idx| plates[idx].center.y < 0.0)
        .collect();
    for bucket in [&mut north_indices, &mut south_indices] {
        for j in (1..bucket.len()).rev() {
            let k = rng.random_range(0..=j);
            bucket.swap(j, k);
        }
    }
    let mut balanced_order = Vec::with_capacity(plate_count);
    let max_len = north_indices.len().max(south_indices.len());
    let north_first = rng.random_range(0..2) == 0;
    for step in 0..max_len {
        let (first, second) = if north_first {
            (&north_indices, &south_indices)
        } else {
            (&south_indices, &north_indices)
        };
        if let Some(&idx) = first.get(step) {
            balanced_order.push(idx);
        }
        if let Some(&idx) = second.get(step) {
            balanced_order.push(idx);
        }
    }
    for &idx in balanced_order.iter().take(major_count) {
        plates[idx].is_major = true;
    }

    // 2. Assign every icosphere vertex to a plate using domain-warped spherical Voronoi.
    let warp_seed = seed.wrapping_add(101);
    let plate_ids: Vec<u16> = planet
        .positions
        .par_iter()
        .map(|&p| {
            let warp = Vec3::new(
                fbm3(p * 2.1 + Vec3::new(1.3, 4.7, 2.9), warp_seed, 3),
                fbm3(p * 2.1 + Vec3::new(7.1, 1.9, 5.3), warp_seed ^ 0xA5A5, 3),
                fbm3(p * 2.1 + Vec3::new(3.7, 8.3, 1.1), warp_seed ^ 0x5A5A, 3),
            );
            let q = (p + warp * 0.24).normalize();

            let mut best_id = 0u16;
            let mut best_score = f32::NEG_INFINITY;
            for plate in &plates {
                let weight_bonus = if plate.is_major { 0.14 } else { 0.0 };
                let score = q.dot(plate.center) + weight_bonus;
                if score > best_score {
                    best_score = score;
                    best_id = plate.id;
                }
            }
            best_id
        })
        .collect();
    planet.plate_id = plate_ids;

    // 3. Seed realistic continental landmasses (~30–35% area) from dispersed craton nuclei
    //    distributed across BOTH Northern and Southern hemispheres via `balanced_order`!
    let craton_count = (major_count + 2).min(plate_count);
    let mut craton_centers = Vec::with_capacity(craton_count);
    for &idx in balanced_order.iter().take(craton_count) {
        let offset = Vec3::new(
            rng.random_range(-0.28..=0.28),
            rng.random_range(-0.28..=0.28),
            rng.random_range(-0.28..=0.28),
        );
        craton_centers.push((plates[idx].center + offset).normalize());
    }

    let cont_seed = seed.wrapping_add(733);
    let cont_scores: Vec<f32> = planet
        .positions
        .par_iter()
        .map(|&p| {
            let warp = Vec3::new(
                fbm3(p * 2.4 + Vec3::new(2.1, 0.7, 6.2), cont_seed, 4),
                fbm3(p * 2.4 + Vec3::new(8.4, 3.3, 1.9), cont_seed ^ 0x1337, 4),
                fbm3(p * 2.4 + Vec3::new(4.9, 9.1, 3.5), cont_seed ^ 0xBEEF, 4),
            );
            let pw = (p + warp * 0.28).normalize();
            let nearest_craton = craton_centers
                .iter()
                .map(|c| pw.dot(*c))
                .fold(f32::NEG_INFINITY, f32::max);
            let macro_noise = fbm3(pw * 1.9, cont_seed.wrapping_add(17), 4);
            let detail_noise = fbm3(p * 6.0, cont_seed.wrapping_add(53), 3);
            nearest_craton * 0.65 + macro_noise * 0.38 + detail_noise * 0.14
        })
        .collect();

    let mut sorted_scores = cont_scores.clone();
    sorted_scores.sort_unstable_by(f32::total_cmp);
    let ratio = config.continental_ratio.clamp(0.15, 0.55);
    let thresh_idx = ((1.0 - ratio) * (n as f32 - 1.0)).round() as usize;
    let cont_threshold = sorted_scores[thresh_idx.min(n - 1)];

    let linear_scale: u8 = 1u8 << (planet.level.saturating_sub(6).min(3));
    let max_b_hops = (16u16 * linear_scale as u16).min(64) as u8;
    let boundary_dist = compute_boundary_hops(&planet.plate_id, &planet.neighbors, max_b_hops);
    let hop_denom = (14.0 * linear_scale as f32).max(14.0);

    let elev_seed = seed.wrapping_add(997);
    let mut crust_type = vec![CrustType::Oceanic; n];
    let mut crust_age = vec![0.0_f32; n];
    let mut elevation = vec![0.0_f32; n];

    crust_type
        .par_iter_mut()
        .zip(crust_age.par_iter_mut())
        .zip(elevation.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((ct, age), elev))| {
            let p = planet.positions[i];
            let s = cont_scores[i];
            let fine = fbm3(p * 8.5, elev_seed, 3);
            if s >= cont_threshold {
                *ct = CrustType::Continental;
                let margin = (s - cont_threshold).max(0.0);
                *age = 120.0 + margin * 350.0;
                *elev = (90.0 + margin.powf(0.85) * 2600.0 + fine * 260.0).clamp(40.0, 2600.0);
            } else {
                *ct = CrustType::Oceanic;
                let hop_frac = (boundary_dist[i] as f32 / hop_denom).clamp(0.0, 1.0);
                let ocean_age = (6.0 + hop_frac * 125.0 + fine * 18.0).clamp(2.0, 160.0);
                *age = ocean_age;
                let base_depth = oceanic_subsidence_depth(ocean_age);
                let shore_prox = ((s - (cont_threshold - 0.14)) / 0.14).clamp(0.0, 1.0);
                let shelf = shore_prox * shore_prox * (base_depth.abs() - 180.0).max(0.0) * 0.72;
                *elev = (base_depth + shelf + fine * 220.0).clamp(-6400.0, -45.0);
            }
        });

    planet.crust_type = crust_type;
    planet.crust_age = crust_age;
    planet.elevation = elevation;
    planet.age_myr = 0.0;
    refresh_temperature_with_lapse(planet);

    // Populate each plate's local reference-frame crust grid at t = 0 (`total_rot = IDENTITY`).
    for i in 0..n {
        let pid = planet.plate_id[i] as usize;
        if pid < plates.len() {
            plates[pid].cells[i] = PlateCell::new(
                planet.crust_type[i],
                planet.crust_age[i],
                planet.elevation[i],
            );
        }
    }

    // 4. Seed 7 fixed deep-mantle hotspots distributed across the sphere.
    //    Compact plume footprints (~110–180 km radius) create realistic volcanic island chains
    //    (Hawaii/Azores) on ocean crust and modest volcanic plateaus on land — never giant circular blobs.
    let mut hotspots = Vec::with_capacity(7);
    for k in 0..7 {
        let y: f32 = rng.random_range(-0.85..=0.85);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let phi = (k as f32 / 7.0) * 2.0 * PI + rng.random_range(-0.35_f32..=0.35);
        hotspots.push(MantleHotspot {
            position: Vec3::new(r * phi.cos(), y, r * phi.sin()).normalize(),
            radius_rad: rng.random_range(0.017..=0.028),
            strength_m_per_myr: rng.random_range(65.0..=115.0),
        });
    }

    let mut state = TectonicState {
        config,
        plates,
        hotspots,
        volcanoes: Vec::new(),
        status: WilsonStatus::NnrActive,
        frozen: false,
        next_plate_id: plate_count as u16,
        suture_events: 0,
        rift_events: 0,
        pair_collision_myr: BTreeMap::new(),
        status_hold_myr: 0.0,
        step_counter: 0,
    };

    recount_plates(planet, &mut state);
    compute_force_driven_poles(planet, &mut state, 1.0);
    seed_initial_volcanoes(planet, &mut state, seed);
    state
}

/// Advances the rigid-body force-driven plate tectonics simulation by `dt_myr` million years.
///
/// No-op when `state.frozen` is true.
pub fn step_tectonics(
    planet: &mut PhysicalPlanet,
    state: &mut TectonicState,
    seed: u64,
    dt_myr: f32,
) {
    if state.frozen || state.plates.is_empty() {
        state.status = WilsonStatus::Frozen;
        return;
    }

    let dt = dt_myr.clamp(0.25, 10.0);
    state.step_counter += 1;
    let n = planet.positions.len();

    // 1. Recompute force-driven Euler poles (Ridge Push + Slab Pull) under strict NNR.
    recount_plates(planet, state);
    compute_force_driven_poles(planet, state, 0.30);

    // 2. Advance every plate's accumulated rigid-body quaternion `total_rot` continuously,
    //    age its occupied crust cells, and apply Parsons-Sclater oceanic thermal subsidence.
    for plate in &mut state.plates {
        if plate.cell_count == 0 {
            continue;
        }
        let speed = plate.omega.length();
        if speed > 1e-7 {
            let dq = Quat::from_axis_angle(plate.omega / speed, speed * dt);
            plate.total_rot = (dq * plate.total_rot).normalize();
            plate.center = (dq * plate.center).normalize();
            for v in &mut state.volcanoes {
                if v.plate_id == plate.id {
                    v.pos = (dq * v.pos).normalize();
                }
            }
        }

        // Age & thermally subside cells directly inside the plate's rigid reference frame.
        let relax_ocean = (0.10 * (dt / 5.0)).clamp(0.0, 0.25);
        let relax_trench = (0.05 * (dt / 5.0)).clamp(0.0, 0.15);
        let relax_peak = (0.015 * (dt / 5.0)).clamp(0.0, 0.08);
        let erode_cont = (0.024 * (dt / 5.0)).clamp(0.0, 0.08);
        let relax_shelf = (0.08 * (dt / 5.0)).clamp(0.0, 0.20);

        plate.cells.par_iter_mut().for_each(|cell| {
            if !cell.is_occupied() {
                return;
            }
            let new_age = cell.age_myr() + dt;
            cell.set_age_myr(new_age);

            if cell.kind == CELL_OCEANIC {
                let target = oceanic_subsidence_depth(new_age);
                let z = cell.elevation;
                let rate = if z < target - 500.0 || z > target + 400.0 {
                    relax_trench
                } else {
                    relax_ocean
                };
                cell.elevation = (z + (target - z) * rate).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
            } else if cell.elevation > 260.0 {
                // Continuous post-orogenic tectonic denudation (~140 Myr half-life):
                // Active colliding margins still easily climb to 5,000-8,800 m, while old
                // inactive ranges wear down into Appalachian/Ural-style hills over 100-300 Myr
                // instead of accumulating a permanent 360-degree mountain rim!
                cell.elevation -= (cell.elevation - 260.0) * erode_cont;
                if cell.elevation > 6500.0 {
                    cell.elevation -= (cell.elevation - 6500.0) * relax_peak;
                }
            } else if cell.elevation < -450.0 {
                cell.elevation += (-450.0 - cell.elevation) * relax_shelf;
            }
        });
    }

    // 3. Exact Inverse Rigid-Body Sampling onto the Level-6 icosphere (in parallel via rayon).
    //    Each world vertex `i` queries plates whose spherical bounding cap covers `pos[i]`.
    //    - 0 hits => genuine divergent rift / mid-ocean ridge gap!
    //    - 1 hit  => exact un-smeared rigid-body crust!
    //    - 2+ hits => exact convergent subduction or continental collision!
    let plate_inv_rots: Vec<Quat> = state
        .plates
        .iter()
        .map(|p| p.total_rot.conjugate())
        .collect();
    let plate_caps: Vec<(Vec3, f32)> = state
        .plates
        .iter()
        .map(|p| (p.center, p.cos_bound))
        .collect();

    #[derive(Clone, Copy)]
    struct PlateHit {
        plate_idx: u16,
        ref_cell_idx: u32,
        cell: PlateCell,
    }

    #[derive(Clone, Copy)]
    struct SampleResult {
        first: Option<PlateHit>,
        second: Option<PlateHit>,
    }

    let samples: Vec<SampleResult> = (0..n)
        .into_par_iter()
        .map(|i| {
            let pos = planet.positions[i];
            let mut first: Option<PlateHit> = None;
            let mut second: Option<PlateHit> = None;

            for (pidx, plate) in state.plates.iter().enumerate() {
                if plate.cell_count == 0 {
                    continue;
                }
                let (cap_center, cos_bound) = plate_caps[pidx];
                if pos.dot(cap_center) < cos_bound {
                    continue;
                }

                // Transform world point back into plate's reference frame.
                let local_pos = (plate_inv_rots[pidx] * pos).normalize();
                let ref_idx =
                    nearest_vertex_global(&planet.positions, &planet.neighbors, local_pos);
                let cell = plate.cells[ref_idx as usize];
                if !cell.is_occupied() {
                    continue;
                }

                let hit = PlateHit {
                    plate_idx: pidx as u16,
                    ref_cell_idx: ref_idx,
                    cell,
                };

                match first {
                    None => first = Some(hit),
                    Some(h0) => {
                        // Prefer keeping continental crust or higher elevation in `first` vs `second`.
                        if second.is_none() {
                            second = Some(hit);
                        } else if hit.cell.kind == CELL_CONTINENTAL && h0.cell.kind == CELL_OCEANIC
                        {
                            second = Some(h0);
                            first = Some(hit);
                        }
                    }
                }
            }

            SampleResult { first, second }
        })
        .collect();

    // 4. Resolve single arrivals, convergent collisions (subduction/orogeny), and divergent gaps.
    //    Modifications to each plate's reference crust buffer are accumulated cleanly per plate.
    let mut next_plate_idx = vec![usize::MAX; n];
    let mut next_ref_idx = vec![0u32; n];
    let mut next_plate_id = vec![0u16; n];
    let mut next_crust_type = vec![CrustType::Oceanic; n];
    let mut next_crust_age = vec![0.0_f32; n];
    let mut next_elevation = vec![-2450.0_f32; n];

    let mut subduct_erase: Vec<(usize, u32)> = Vec::new();
    let mut ref_elev_delta: Vec<(usize, u32, f32)> = Vec::new();
    let mut gap_vertices: Vec<usize> = Vec::new();
    let mut cont_cont_contacts: BTreeMap<(u16, u16), u32> = BTreeMap::new();
    let mut cont_collision_world: Vec<(usize, f32)> = Vec::new();
    let mut volcanic_arc_world: Vec<(usize, f32)> = Vec::new();
    let mut trench_world: Vec<usize> = Vec::new();

    let noise_seed = seed.wrapping_add(state.step_counter.wrapping_mul(31337));

    for (i, sample) in samples.iter().enumerate() {
        match (sample.first, sample.second) {
            // Exact rigid-body interior cell.
            (Some(a), None) => {
                let pidx = a.plate_idx as usize;
                next_plate_idx[i] = pidx;
                next_ref_idx[i] = a.ref_cell_idx;
                next_plate_id[i] = state.plates[pidx].id;
                next_crust_type[i] = a.cell.crust_type();
                next_crust_age[i] = a.cell.age_myr();
                next_elevation[i] = a.cell.elevation;
            }
            // Convergent overlap between two distinct rigid plates!
            (Some(a), Some(b)) => {
                let idx_a = a.plate_idx as usize;
                let idx_b = b.plate_idx as usize;
                let pos = planet.positions[i];
                let rel_speed = (state.plates[idx_a].omega - state.plates[idx_b].omega)
                    .cross(pos)
                    .length();
                let intensity = (rel_speed / 0.0045).clamp(0.25, 2.0) * (dt / 5.0);
                // Ridged multifractal modulation carves sharp folded mountain crests instead of smooth domes.
                let ridge = (1.0 - fbm3(pos * 13.0, noise_seed, 3).abs()).clamp(0.0, 1.0);
                let rough = 0.50 + 0.95 * ridge * ridge;

                match (a.cell.crust_type(), b.cell.crust_type()) {
                    // Continental vs. Continental -> Himalayan orogeny + collision damping!
                    (CrustType::Continental, CrustType::Continental) => {
                        let (win, lose) = if a.cell.elevation >= b.cell.elevation {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        let widx = win.plate_idx as usize;
                        let lidx = lose.plate_idx as usize;
                        let uplift = 520.0 * intensity * rough;
                        ref_elev_delta.push((widx, win.ref_cell_idx, uplift));
                        ref_elev_delta.push((lidx, lose.ref_cell_idx, uplift * 0.7));
                        cont_collision_world.push((i, uplift * 0.42));

                        next_plate_idx[i] = widx;
                        next_ref_idx[i] = win.ref_cell_idx;
                        next_plate_id[i] = state.plates[widx].id;
                        next_crust_type[i] = CrustType::Continental;
                        next_crust_age[i] = win.cell.age_myr().max(lose.cell.age_myr());
                        next_elevation[i] = (win.cell.elevation + uplift).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);

                        let pair = ordered_pair(state.plates[idx_a].id, state.plates[idx_b].id);
                        *cont_cont_contacts.entry(pair).or_insert(0) += 1;
                    }
                    // Oceanic vs. Continental -> Oceanic slab subducts & is consumed; continent uplifts!
                    (CrustType::Continental, CrustType::Oceanic)
                    | (CrustType::Oceanic, CrustType::Continental) => {
                        let (cont, ocean) = if a.cell.kind == CELL_CONTINENTAL {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        let cidx = cont.plate_idx as usize;
                        let oidx = ocean.plate_idx as usize;
                        let uplift = 360.0 * intensity * rough;

                        // Consume the subducted oceanic cell so oceanic plates truly shrink into trenches!
                        // Direct shoreline cell gets a softer coastal rise while the main cordillera
                        // peaks 1-2 rings inland via `volcanic_arc_world` (Andes / Cascades profile).
                        subduct_erase.push((oidx, ocean.ref_cell_idx));
                        ref_elev_delta.push((cidx, cont.ref_cell_idx, uplift * 0.68));
                        volcanic_arc_world.push((i, uplift * 0.62));
                        trench_world.push(i);

                        next_plate_idx[i] = cidx;
                        next_ref_idx[i] = cont.ref_cell_idx;
                        next_plate_id[i] = state.plates[cidx].id;
                        next_crust_type[i] = CrustType::Continental;
                        next_crust_age[i] = cont.cell.age_myr();
                        next_elevation[i] = (cont.cell.elevation + uplift).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
                    }
                    // Oceanic vs. Oceanic -> Older denser slab subducts; younger raises volcanic island arc!
                    (CrustType::Oceanic, CrustType::Oceanic) => {
                        let (over, sub) = if a.cell.age_tenths <= b.cell.age_tenths {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        let vidx = over.plate_idx as usize;
                        let sidx = sub.plate_idx as usize;
                        let arc_uplift = 290.0 * intensity * rough;

                        subduct_erase.push((sidx, sub.ref_cell_idx));
                        ref_elev_delta.push((vidx, over.ref_cell_idx, arc_uplift));
                        volcanic_arc_world.push((i, arc_uplift * 0.42));
                        trench_world.push(i);

                        next_plate_idx[i] = vidx;
                        next_ref_idx[i] = over.ref_cell_idx;
                        next_plate_id[i] = state.plates[vidx].id;
                        next_crust_type[i] = CrustType::Oceanic;
                        next_crust_age[i] = over.cell.age_myr();
                        next_elevation[i] = (over.cell.elevation + arc_uplift).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
                    }
                }
            }
            // Genuine divergent gap: exposed mantle births fresh oceanic crust at mid-ocean ridge height!
            (None, _) => {
                gap_vertices.push(i);
            }
        }
    }

    // Resolve divergent gap cells via multi-pass flood from bordering plates so even wide rifts
    // fill symmetrically with fresh `0 Myr` mid-ocean ridge oceanic crust (NEVER continental!).
    let mut was_gap_cell = vec![false; n];
    for &gi in &gap_vertices {
        was_gap_cell[gi] = true;
    }
    let mut remaining_gaps = gap_vertices;
    for _pass in 0..8 {
        if remaining_gaps.is_empty() {
            break;
        }
        let mut still_empty = Vec::new();
        let mut newly_filled: Vec<(usize, usize)> = Vec::new();

        for &i in &remaining_gaps {
            // Pick the bordering plate whose centroid is closest (symmetric ridge spreading).
            let pos = planet.positions[i];
            let mut best_pidx = usize::MAX;
            let mut best_dot = f32::NEG_INFINITY;
            for &nbr in &planet.neighbors[i] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let npidx = next_plate_idx[nbr as usize];
                if npidx != usize::MAX {
                    let d = pos.dot(state.plates[npidx].center);
                    if d > best_dot {
                        best_dot = d;
                        best_pidx = npidx;
                    }
                }
            }
            if best_pidx != usize::MAX {
                newly_filled.push((i, best_pidx));
            } else {
                still_empty.push(i);
            }
        }

        if newly_filled.is_empty() {
            // Fallback for any isolated gap: assign to nearest active plate center.
            for &i in &still_empty {
                let pos = planet.positions[i];
                let mut best_pidx = 0usize;
                let mut best_dot = f32::NEG_INFINITY;
                for (pidx, p) in state.plates.iter().enumerate() {
                    if p.cell_count > 0 {
                        let d = pos.dot(p.center);
                        if d > best_dot {
                            best_dot = d;
                            best_pidx = pidx;
                        }
                    }
                }
                newly_filled.push((i, best_pidx));
            }
            still_empty.clear();
        }

        for (i, pidx) in newly_filled {
            let pos = planet.positions[i];
            let local_pos = (plate_inv_rots[pidx] * pos).normalize();
            let ref_idx = nearest_vertex_global(&planet.positions, &planet.neighbors, local_pos);
            let ridge_jitter = fbm3(pos * 12.0, noise_seed, 2) * 220.0;
            let elev = -2420.0 + ridge_jitter;
            let fresh_cell = PlateCell::new(CrustType::Oceanic, 0.0, elev);

            state.plates[pidx].cells[ref_idx as usize] = fresh_cell;
            next_plate_idx[i] = pidx;
            next_ref_idx[i] = ref_idx;
            next_plate_id[i] = state.plates[pidx].id;
            next_crust_type[i] = CrustType::Oceanic;
            next_crust_age[i] = 0.0;
            next_elevation[i] = elev;
        }

        remaining_gaps = still_empty;
    }

    // 5. Continuous boundary-velocity orogeny, trenches, volcanic arcs, and spreading ridges.
    for i in 0..n {
        let idx_i = next_plate_idx[i];
        if idx_i == usize::MAX {
            continue;
        }
        let pid_i = state.plates[idx_i].id;
        let pos_i = planet.positions[i];
        let v_i = state.plates[idx_i].omega.cross(pos_i);
        let crust_i = next_crust_type[i];
        let age_i = next_crust_age[i];

        for &nbr in &planet.neighbors[i] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let j = nbr as usize;
            let idx_j = next_plate_idx[j];
            if idx_j == usize::MAX || idx_i == idx_j {
                continue;
            }
            let pid_j = state.plates[idx_j].id;

            let raw_dir = planet.positions[j] - pos_i;
            let dir_ij = (raw_dir - pos_i * raw_dir.dot(pos_i)).normalize_or_zero();
            if dir_ij.length_squared() < 1e-6 {
                continue;
            }

            let v_j = state.plates[idx_j].omega.cross(pos_i);
            let conv = (v_i - v_j).dot(dir_ij);
            let crust_j = next_crust_type[j];
            let age_j = next_crust_age[j];

            if conv > 0.0003 {
                let norm = (conv / 0.0045).clamp(0.15, 2.0) * (dt / 5.0);
                let ridge = (1.0 - fbm3(pos_i * 13.0, noise_seed, 3).abs()).clamp(0.0, 1.0);
                let rough = 0.50 + 0.95 * ridge * ridge;

                match (crust_i, crust_j) {
                    (CrustType::Continental, CrustType::Continental) => {
                        let boost = 390.0 * norm * rough;
                        ref_elev_delta.push((idx_i, next_ref_idx[i], boost));
                        volcanic_arc_world.push((i, boost * 0.44));
                        if i < j {
                            let pair = ordered_pair(pid_i, pid_j);
                            *cont_cont_contacts.entry(pair).or_insert(0) += 1;
                        }
                    }
                    (CrustType::Continental, CrustType::Oceanic) => {
                        let boost = 280.0 * norm * rough;
                        ref_elev_delta.push((idx_i, next_ref_idx[i], boost * 0.65));
                        volcanic_arc_world.push((i, boost * 0.60));
                    }
                    (CrustType::Oceanic, CrustType::Continental) => {
                        ref_elev_delta.push((idx_i, next_ref_idx[i], -280.0 * norm));
                    }
                    (CrustType::Oceanic, CrustType::Oceanic) => {
                        if age_i > age_j {
                            ref_elev_delta.push((idx_i, next_ref_idx[i], -300.0 * norm));
                        } else {
                            let boost = 190.0 * norm * rough;
                            ref_elev_delta.push((idx_i, next_ref_idx[i], boost));
                            volcanic_arc_world.push((i, boost * 0.35));
                        }
                    }
                }
            } else if conv < -0.0003 && crust_i == CrustType::Oceanic {
                let div_norm = ((-conv) / 0.0045).clamp(0.15, 1.8) * (dt / 5.0);
                let ridge_target = -2380.0;
                let dz = (ridge_target - next_elevation[i]) * (0.18 * div_norm).clamp(0.0, 0.35);
                ref_elev_delta.push((idx_i, next_ref_idx[i], dz));
            } else if conv < -0.0002 && crust_i == CrustType::Continental && next_elevation[i] > 260.0 {
                // Divergent / rifted continental margin: thermal subsidence creates flat coastal plains!
                let passive_rate = (0.10 * (dt / 5.0)).clamp(0.0, 0.22);
                ref_elev_delta.push((
                    idx_i,
                    next_ref_idx[i],
                    (160.0 - next_elevation[i]) * passive_rate,
                ));
            }
        }
    }

    // 5b. True Passive Continental Margin Relaxation (~80% of real Earth coastlines!):
    // Any continental shoreline bordering same-plate oceanic crust (no active subduction!)
    // gradually flattens into Atlantic-style coastal plains & lowlands over ~35-50 Myr,
    // preventing "bathtub continents" ringed by permanent mountains after 200-500 Myr.
    let passive_coast_rate = (0.095 * (dt / 5.0)).clamp(0.0, 0.22);
    for i in 0..n {
        let idx_i = next_plate_idx[i];
        if idx_i == usize::MAX || next_crust_type[i] != CrustType::Continental {
            continue;
        }
        let z_i = next_elevation[i];
        if z_i <= 260.0 {
            continue;
        }
        let mut borders_same_plate_ocean = false;
        let mut borders_other_plate = false;
        for &nbr in &planet.neighbors[i] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let j = nbr as usize;
            let idx_j = next_plate_idx[j];
            if idx_j == usize::MAX {
                continue;
            }
            if idx_j != idx_i {
                borders_other_plate = true;
                break;
            } else if next_crust_type[j] == CrustType::Oceanic {
                borders_same_plate_ocean = true;
            }
        }
        if borders_same_plate_ocean && !borders_other_plate {
            ref_elev_delta.push((idx_i, next_ref_idx[i], (150.0 - z_i) * passive_coast_rate));
        }
    }

    // Broaden Himalayan / Tibetan Plateau uplift 2 rings outward across BOTH colliding continents
    // so continental collisions raise a solid highland belt rather than a hollow double-wall.
    let mut foreland_cells: Vec<(usize, usize, f32)> = Vec::new();
    for &(cell_i, boost) in &cont_collision_world {
        for &nbr in &planet.neighbors[cell_i] {
            if nbr != NO_NEIGHBOR {
                let ni = nbr as usize;
                let npidx = next_plate_idx[ni];
                if npidx != usize::MAX && next_crust_type[ni] == CrustType::Continental {
                    ref_elev_delta.push((npidx, next_ref_idx[ni], boost * 0.58));
                    for &nbr2 in &planet.neighbors[ni] {
                        if nbr2 != NO_NEIGHBOR {
                            let n2 = nbr2 as usize;
                            let n2pidx = next_plate_idx[n2];
                            if n2pidx != usize::MAX
                                && next_crust_type[n2] == CrustType::Continental
                            {
                                ref_elev_delta.push((n2pidx, next_ref_idx[n2], boost * 0.24));
                                for &nbr3 in &planet.neighbors[n2] {
                                    if nbr3 != NO_NEIGHBOR {
                                        let n3 = nbr3 as usize;
                                        let n3pidx = next_plate_idx[n3];
                                        if n3pidx != usize::MAX
                                            && next_crust_type[n3] == CrustType::Continental
                                            && next_elevation[n3] > 260.0
                                            && next_elevation[n3] < 1100.0
                                        {
                                            foreland_cells.push((n3, n3pidx, boost));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Deduplicate ring-3 flexural foreland basin subsidence (Indo-Gangetic Plain style) so each
    // foreland cell subsides gently at most once per step and never drops below +150 m.
    foreland_cells.sort_unstable_by_key(|&(cell, _, _)| cell);
    foreland_cells.dedup_by_key(|entry| entry.0);
    for (n3, n3pidx, boost) in foreland_cells {
        let max_drop = (next_elevation[n3] - 150.0).max(0.0);
        let drop = (boost * 0.06).min(18.0).min(max_drop);
        if drop > 0.1 {
            ref_elev_delta.push((n3pidx, next_ref_idx[n3], -drop));
        }
    }

    // Broaden volcanic mountain arcs & continental cordilleras inland (2-3 rings on continents
    // for realistic 150-350 km wide Andean/Himalayan belts instead of 1-cell coastal walls!).
    for &(cell_i, boost) in &volcanic_arc_world {
        let pidx = next_plate_idx[cell_i];
        if pidx == usize::MAX {
            continue;
        }
        let is_ocean_arc = next_crust_type[cell_i] == CrustType::Oceanic;
        for &nbr in &planet.neighbors[cell_i] {
            if nbr != NO_NEIGHBOR {
                let ni = nbr as usize;
                if next_plate_idx[ni] == pidx {
                    ref_elev_delta.push((pidx, next_ref_idx[ni], boost));
                    for &nbr2 in &planet.neighbors[ni] {
                        if nbr2 != NO_NEIGHBOR {
                            let ni2 = nbr2 as usize;
                            if ni2 != cell_i && next_plate_idx[ni2] == pidx {
                                if is_ocean_arc {
                                    let cluster = 0.50
                                        + 0.50
                                            * fbm3(planet.positions[ni2] * 22.0, noise_seed, 2)
                                                .abs();
                                    ref_elev_delta.push((
                                        pidx,
                                        next_ref_idx[ni2],
                                        boost * 0.24 * cluster,
                                    ));
                                } else if next_crust_type[ni2] == CrustType::Continental {
                                    // Continental inland cordillera & foothill apron (2nd & 3rd ring).
                                    ref_elev_delta.push((pidx, next_ref_idx[ni2], boost * 0.42));
                                    for &nbr3 in &planet.neighbors[ni2] {
                                        if nbr3 != NO_NEIGHBOR {
                                            let ni3 = nbr3 as usize;
                                            if ni3 != ni
                                                && next_plate_idx[ni3] == pidx
                                                && next_crust_type[ni3] == CrustType::Continental
                                            {
                                                ref_elev_delta.push((
                                                    pidx,
                                                    next_ref_idx[ni3],
                                                    boost * 0.16,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for &cell_i in &trench_world {
        let pidx = next_plate_idx[cell_i];
        for &nbr in &planet.neighbors[cell_i] {
            if nbr != NO_NEIGHBOR {
                let ni = nbr as usize;
                let npidx = next_plate_idx[ni];
                if npidx != usize::MAX && npidx != pidx && next_crust_type[ni] == CrustType::Oceanic
                {
                    // Do not carve a deep ocean trench inside a pinched inter-continental bay.
                    let cont_surround = planet.neighbors[ni]
                        .iter()
                        .filter(|&&k| {
                            k != NO_NEIGHBOR && next_crust_type[k as usize] == CrustType::Continental
                        })
                        .count();
                    if cont_surround < 3 {
                        ref_elev_delta.push((npidx, next_ref_idx[ni], -420.0 * (dt / 5.0)));
                    }
                }
            }
        }
    }

    // 6. Apply fixed deep-mantle hotspots directly into the riding plate's reference crust!
    //    - Oceanic crust: builds compact volcanic island chains (capped at ~2,200 m).
    //    - Continental crust: builds organic volcanic plateaus/calderas (capped at ~2,600 m) so
    //      plumes never inflate giant circular 9,000 m snow domes!
    for hotspot in &state.hotspots {
        let cos_limit = (hotspot.radius_rad * 2.2).cos();
        let inv_sigma2 = 1.0 / (hotspot.radius_rad * hotspot.radius_rad).max(1e-5);
        for i in 0..n {
            let dot = planet.positions[i].dot(hotspot.position);
            if dot > cos_limit {
                let pidx = next_plate_idx[i];
                if pidx == usize::MAX {
                    continue;
                }
                let ang = dot.clamp(-1.0, 1.0).acos();
                let falloff = (-0.5 * ang * ang * inv_sigma2).exp();
                if falloff > 0.05 {
                    let cur_z = state.plates[pidx].cells[next_ref_idx[i] as usize].elevation;
                    let crag = 0.55 + 0.45 * (1.0 - fbm3(planet.positions[i] * 18.0, noise_seed, 2).abs());
                    let (raw_boost, cap_m) = if next_crust_type[i] == CrustType::Oceanic {
                        (hotspot.strength_m_per_myr * dt * falloff * crag * 1.25, 3800.0)
                    } else {
                        (hotspot.strength_m_per_myr * dt * falloff * crag * 0.45, 3600.0)
                    };
                    let boost = if cur_z < cap_m {
                        raw_boost.min(cap_m - cur_z)
                    } else {
                        0.0
                    };
                    if boost > 0.0 {
                        ref_elev_delta.push((pidx, next_ref_idx[i], boost));
                    }
                }
            }
        }
    }

    // Commit subduction erasures and elevation impulses to each plate's reference crust buffer.
    // Positive tectonic uplift experiences realistic quadratic isostatic resistance above 2,200 m
    // so chains form jagged 2,500–6,800 m ranges (rare Himalayan crests up to ~7,600 m) without
    // ever hitting an artificial flat 9,000 m ceiling!
    for (pidx, ref_idx) in subduct_erase {
        state.plates[pidx].cells[ref_idx as usize] = PlateCell::empty();
    }
    for (pidx, ref_idx, dz) in ref_elev_delta {
        let cell = &mut state.plates[pidx].cells[ref_idx as usize];
        if cell.is_occupied() {
            let effective_dz = if dz > 0.0 && cell.elevation > 3200.0 {
                let headroom = ((8950.0 - cell.elevation) / 5750.0).clamp(0.0, 1.0);
                dz * headroom.powf(1.25)
            } else {
                dz
            };
            cell.elevation = (cell.elevation + effective_dz).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
        }
    }

    // Refresh world-space arrays directly from updated rigid plate cells (zero cumulative blur!).
    for i in 0..n {
        let pidx = next_plate_idx[i];
        if pidx != usize::MAX {
            let c = state.plates[pidx].cells[next_ref_idx[i] as usize];
            if c.is_occupied() {
                next_elevation[i] = c.elevation;
                next_crust_age[i] = c.age_myr();
                next_crust_type[i] = c.crust_type();
            }
        }
    }

    // Live Accretionary Wedge / Tethys Suture Closure:
    // Single O(N) connected-component scan over all sub-sea-level / oceanic cells.
    // Closes ONLY old oceanic pockets (<= 24 cells) that are genuinely trapped inside an
    // active continental collision (`cont_cont_contacts`) or already-sutured single-plate
    // mountain interior — NEVER touching freshly opened divergent rifts (`was_gap_cell` or
    // young < 15 Myr spreading crust) or open oceans!
    {
        let mut visited = vec![false; n];
        for start in 0..n {
            if visited[start]
                || (next_crust_type[start] == CrustType::Continental && next_elevation[start] > 0.0)
            {
                continue;
            }
            visited[start] = true;
            let mut comp = vec![start];
            let mut stack = vec![start];
            let mut border_elev_sum = 0.0_f32;
            let mut border_cnt = 0u32;
            let mut has_young_rift_crust =
                was_gap_cell[start] || next_crust_age[start] < 15.0;
            let mut first_border_plate = u16::MAX;
            let mut has_multiple_border_plates = false;
            let mut has_colliding_border_pair = false;

            while let Some(u) = stack.pop() {
                for &nbr in &planet.neighbors[u] {
                    if nbr == NO_NEIGHBOR {
                        continue;
                    }
                    let ni = nbr as usize;
                    let is_dry_cont = next_crust_type[ni] == CrustType::Continental
                        && next_elevation[ni] > 0.0;
                    if is_dry_cont {
                        if comp.len() <= 24 {
                            border_elev_sum += next_elevation[ni];
                            border_cnt += 1;
                            let npid = next_plate_id[ni];
                            if first_border_plate == u16::MAX {
                                first_border_plate = npid;
                            } else if npid != first_border_plate {
                                has_multiple_border_plates = true;
                                let pair = ordered_pair(first_border_plate, npid);
                                if cont_cont_contacts.contains_key(&pair) {
                                    has_colliding_border_pair = true;
                                }
                            }
                        }
                    } else if !visited[ni] {
                        visited[ni] = true;
                        comp.push(ni);
                        if was_gap_cell[ni] || next_crust_age[ni] < 15.0 {
                            has_young_rift_crust = true;
                        }
                        stack.push(ni);
                    }
                }
            }

            // Never close a divergent/opening rift (young < 15 Myr crust or multi-plate non-colliding gap)!
            let valid_collision_or_interior =
                !has_multiple_border_plates || has_colliding_border_pair;
            if comp.len() <= 24
                && !has_young_rift_crust
                && valid_collision_or_interior
                && border_cnt > 0
            {
                let avg_border = border_elev_sum / border_cnt as f32;
                if avg_border > 500.0 {
                    let healed_z = (avg_border * 0.72).clamp(420.0, 3600.0);
                    for &ci in &comp {
                        let pidx = next_plate_idx[ci];
                        if pidx != usize::MAX {
                            let ridx = next_ref_idx[ci] as usize;
                            let cell = &mut state.plates[pidx].cells[ridx];
                            if cell.is_occupied() {
                                cell.kind = CELL_CONTINENTAL;
                                cell.elevation = healed_z;
                            }
                        }
                        next_crust_type[ci] = CrustType::Continental;
                        next_elevation[ci] = healed_z;
                    }
                }
            }
        }
    }

    // Single gentle display smoothing pass (6% neighbor blend) on world elevation only —
    // never fed back into `plate.cells`, so continents stay crisp forever!
    let display_elev: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr != NO_NEIGHBOR {
                    sum += next_elevation[nbr as usize];
                    cnt += 1.0;
                }
            }
            let avg = if cnt > 0.0 { sum / cnt } else { next_elevation[i] };
            (next_elevation[i] * 0.94 + avg * 0.06).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M)
        })
        .collect();

    planet.plate_id = next_plate_id;
    planet.crust_type = next_crust_type;
    planet.crust_age = next_crust_age;
    planet.elevation = display_elev;
    planet.age_myr += dt;

    // 6b. Update tracked volcanic mountains (subduction stratovolcanoes, oceanic shield
    //     volcanoes & continental supervolcano calderas) and carve their distinctive profiles!
    update_volcanoes_step(
        planet,
        state,
        &volcanic_arc_world,
        &next_plate_idx,
        &next_ref_idx,
        dt,
        noise_seed,
    );

    // 7. Continental Collision Damping & Deterministic Plate Suturing.
    recount_plates(planet, state);
    let mut sutured_this_step = false;

    state.pair_collision_myr.retain(|pair, myr| {
        if let Some(&count) = cont_cont_contacts.get(pair) {
            if count >= 6 {
                *myr += dt;
                return true;
            }
        }
        *myr -= dt * 0.5;
        *myr > 0.0
    });
    for (&pair, &count) in &cont_cont_contacts {
        if count >= 6 {
            state.pair_collision_myr.entry(pair).or_insert(dt);
        }
    }

    let mut suture_pair: Option<(u16, u16)> = None;
    for plate in &mut state.plates {
        plate.collision_damping = (plate.collision_damping * 0.80).max(0.0);
    }

    for (&(pa, pb), &contact_myr) in &state.pair_collision_myr {
        if let (Some(ia), Some(ib)) = (
            state.plates.iter().position(|p| p.id == pa && p.cell_count > 0),
            state.plates.iter().position(|p| p.id == pb && p.cell_count > 0),
        ) {
            state.plates[ia].collision_damping = (state.plates[ia].collision_damping + 0.35).min(0.85);
            state.plates[ib].collision_damping = (state.plates[ib].collision_damping + 0.35).min(0.85);

            let rel_omega = (state.plates[ia].omega - state.plates[ib].omega).length();
            let active_plates = state.active_plate_count();
            if active_plates > 6 && (contact_myr >= 16.0 || (contact_myr >= 10.0 && rel_omega < 0.0045))
            {
                suture_pair = Some((pa, pb));
                break;
            }
        }
    }

    if let Some((pa, pb)) = suture_pair {
        if suture_plates(planet, state, pa, pb) {
            sutured_this_step = true;
            state.suture_events += 1;
            state.status = WilsonStatus::Suturing;
            state.status_hold_myr = 15.0;
        }
    }

    // 8. Supercontinent Rifting (completing the Wilson Cycle!).
    let mut rifted_this_step = false;
    let total_continental: u32 = state.plates.iter().map(|p| p.continental_cells).sum();
    let active_plates = state.active_plate_count();

    if total_continental > 0 && active_plates < 26 {
        let mut rift_candidate: Option<u16> = None;
        for plate in &mut state.plates {
            let cont_share = plate.continental_cells as f32 / total_continental as f32;
            let planet_share = plate.continental_cells as f32 / n as f32;
            if cont_share >= 0.34 && planet_share >= 0.11 {
                plate.supercontinent_age_myr += dt;
                if plate.supercontinent_age_myr >= 40.0 && rift_candidate.is_none() {
                    rift_candidate = Some(plate.id);
                }
            } else {
                plate.supercontinent_age_myr = (plate.supercontinent_age_myr - dt * 0.5).max(0.0);
            }
        }

        if let Some(pid) = rift_candidate {
            if rift_supercontinent(planet, state, pid, seed) {
                rifted_this_step = true;
                state.rift_events += 1;
                state.status = WilsonStatus::Rifting;
                state.status_hold_myr = 15.0;
            }
        }
    }

    // Recompute centroids, bounding caps, and strict NNR Euler poles at the end of every step.
    recount_plates(planet, state);
    if sutured_this_step || rifted_this_step {
        compute_force_driven_poles(planet, state, 0.70);
    } else {
        enforce_no_net_rotation(&mut state.plates);
    }

    if !sutured_this_step && !rifted_this_step {
        if state.status_hold_myr > 0.0 {
            state.status_hold_myr = (state.status_hold_myr - dt).max(0.0);
            if state.status_hold_myr <= 0.0 {
                state.status = WilsonStatus::NnrActive;
            }
        } else {
            state.status = WilsonStatus::NnrActive;
        }
    }

    refresh_temperature_with_lapse(planet);
}

/// Computes each plate's Euler rotation vector from **Ridge Push** + **Slab Pull** +
/// basal mantle convection, then projects onto the strict **No-Net-Rotation (NNR)** frame.
pub fn compute_force_driven_poles(
    planet: &PhysicalPlanet,
    state: &mut TectonicState,
    blend: f32,
) {
    let plate_count = state.plates.len();
    if plate_count == 0 {
        return;
    }

    let max_id = state.plates.iter().map(|p| p.id as usize).max().unwrap_or(0);
    let mut idx_by_id = vec![usize::MAX; max_id + 1];
    for (idx, p) in state.plates.iter().enumerate() {
        idx_by_id[p.id as usize] = idx;
    }

    let mut torques = vec![Vec3::ZERO; plate_count];
    let mut boundary_edges = vec![0u32; plate_count];

    for (i, nbrs) in planet.neighbors.iter().enumerate() {
        let pid_i = planet.plate_id[i] as usize;
        let pi = *idx_by_id.get(pid_i).unwrap_or(&usize::MAX);
        if pi == usize::MAX {
            continue;
        }
        let pos_i = planet.positions[i];
        let crust_i = planet.crust_type[i];
        let age_i = planet.crust_age[i];

        for &nbr in nbrs {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let j = nbr as usize;
            let pid_j = planet.plate_id[j] as usize;
            if pid_i == pid_j {
                continue;
            }
            let pj = *idx_by_id.get(pid_j).unwrap_or(&usize::MAX);
            if pj == usize::MAX {
                continue;
            }

            let raw_dir = planet.positions[j] - pos_i;
            let tangent = (raw_dir - pos_i * raw_dir.dot(pos_i)).normalize_or_zero();
            if tangent.length_squared() < 1e-6 {
                continue;
            }

            let crust_j = planet.crust_type[j];
            let age_j = planet.crust_age[j];
            let mut force = Vec3::ZERO;

            // Ridge Push: young buoyant oceanic crust pushes plate AWAY from divergent boundary.
            if crust_i == CrustType::Oceanic && age_i < 45.0 {
                let youth = 1.0 - (age_i / 45.0);
                force -= tangent * (0.65 * youth);
            }

            // Slab Pull: old dense oceanic crust (> 50 Myr) sinks & pulls plate TOWARD trench.
            if crust_i == CrustType::Oceanic && age_i > 50.0 {
                let subducts = crust_j == CrustType::Continental || age_j + 12.0 < age_i;
                if subducts {
                    let slab_weight = ((age_i - 50.0) / 90.0).clamp(0.15, 1.6);
                    force += tangent * (1.35 * slab_weight);
                }
            }

            if force.length_squared() > 0.0 {
                torques[pi] += pos_i.cross(force);
                boundary_edges[pi] += 1;
            }
        }
    }

    // Calibrated to realistic Earth plate velocities (~1.5..5.5 cm/yr => 0.002..0.0085 rad/Myr).
    let blend = blend.clamp(0.05, 1.0);
    for (idx, plate) in state.plates.iter_mut().enumerate() {
        if plate.cell_count == 0 {
            plate.omega = Vec3::ZERO;
            continue;
        }

        let norm = (boundary_edges[idx] as f32).max(12.0);
        let boundary_omega = (torques[idx] / norm) * 0.011;
        let mut target_omega = boundary_omega + plate.mantle_bias;

        target_omega *= 1.0 - plate.collision_damping * 0.82;

        let speed = target_omega.length();
        const MAX_SPEED: f32 = 0.0085;
        if speed > MAX_SPEED {
            target_omega *= MAX_SPEED / speed;
        }

        plate.omega = plate.omega.lerp(target_omega, blend);
    }

    enforce_no_net_rotation(&mut state.plates);
}

/// Projects all plate Euler vectors onto the strict No-Net-Rotation (NNR) frame:
/// `sum(area_i * omega_i) == 0`.
pub fn enforce_no_net_rotation(plates: &mut [TectonicPlate]) {
    let mut total_area = 0.0_f64;
    let mut weighted_omega = [0.0_f64; 3];

    for p in plates.iter() {
        let a = p.cell_count as f64;
        if a > 0.0 {
            total_area += a;
            weighted_omega[0] += a * p.omega.x as f64;
            weighted_omega[1] += a * p.omega.y as f64;
            weighted_omega[2] += a * p.omega.z as f64;
        }
    }

    if total_area <= 0.0 {
        return;
    }

    let mean_omega = Vec3::new(
        (weighted_omega[0] / total_area) as f32,
        (weighted_omega[1] / total_area) as f32,
        (weighted_omega[2] / total_area) as f32,
    );

    for p in plates.iter_mut() {
        if p.cell_count > 0 {
            p.omega -= mean_omega;
        } else {
            p.omega = Vec3::ZERO;
        }
    }
}

/// Merges two collided plates (`pa` and `pb`) into the larger plate and re-bakes its rigid grid.
fn suture_plates(
    planet: &mut PhysicalPlanet,
    state: &mut TectonicState,
    pa: u16,
    pb: u16,
) -> bool {
    let Some(ia) = state.plates.iter().position(|p| p.id == pa) else {
        return false;
    };
    let Some(ib) = state.plates.iter().position(|p| p.id == pb) else {
        return false;
    };
    if ia == ib || state.plates[ia].cell_count == 0 || state.plates[ib].cell_count == 0 {
        return false;
    }

    let (keep_idx, absorb_idx) = if state.plates[ia].cell_count >= state.plates[ib].cell_count {
        (ia, ib)
    } else {
        (ib, ia)
    };
    let keep_id = state.plates[keep_idx].id;
    let absorb_id = state.plates[absorb_idx].id;

    let area_k = state.plates[keep_idx].cell_count as f32;
    let area_a = state.plates[absorb_idx].cell_count as f32;
    let blended_omega =
        (state.plates[keep_idx].omega * area_k + state.plates[absorb_idx].omega * area_a)
            / (area_k + area_a).max(1.0);

    // Re-bake the merged plate's rigid reference grid directly from current world state.
    let n = planet.positions.len();
    for i in 0..n {
        if planet.plate_id[i] == absorb_id {
            planet.plate_id[i] = keep_id;
        }
    }

    // Tethys-closure healing: when two continents weld together, close any small trapped
    // oceanic / sub-sea-level pockets (<= 24 cells completely surrounded by the merged
    // continent) into an uplifted highland suture plateau instead of leaving -2,000 m pits!
    let mut visited = vec![false; n];
    for start in 0..n {
        if visited[start]
            || planet.plate_id[start] != keep_id
            || (planet.crust_type[start] == CrustType::Continental && planet.elevation[start] > 0.0)
        {
            continue;
        }
        visited[start] = true;
        let mut comp = vec![start];
        let mut stack = vec![start];
        let mut touches_open_ocean = false;
        let mut border_elev_sum = 0.0_f32;
        let mut border_cnt = 0u32;

        while let Some(u) = stack.pop() {
            for &nbr in &planet.neighbors[u] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let ni = nbr as usize;
                let is_dry_merged_cont = planet.plate_id[ni] == keep_id
                    && planet.crust_type[ni] == CrustType::Continental
                    && planet.elevation[ni] > 0.0;
                if is_dry_merged_cont {
                    border_elev_sum += planet.elevation[ni];
                    border_cnt += 1;
                } else if planet.plate_id[ni] != keep_id {
                    touches_open_ocean = true;
                } else if !visited[ni] {
                    visited[ni] = true;
                    comp.push(ni);
                    if comp.len() > 28 {
                        touches_open_ocean = true;
                    }
                    stack.push(ni);
                }
            }
        }

        if !touches_open_ocean && comp.len() <= 24 && border_cnt > 0 {
            let avg_border = (border_elev_sum / border_cnt as f32).clamp(450.0, 4200.0);
            let plateau_z = (avg_border * 0.72).clamp(550.0, 3200.0);
            for &ci in &comp {
                planet.crust_type[ci] = CrustType::Continental;
                planet.elevation[ci] = plateau_z;
            }
        }
    }

    let mut baked_cells = vec![PlateCell::empty(); n];
    for i in 0..n {
        if planet.plate_id[i] == keep_id {
            baked_cells[i] = PlateCell::new(
                planet.crust_type[i],
                planet.crust_age[i],
                planet.elevation[i],
            );
        }
    }

    state.plates[keep_idx].omega = blended_omega;
    state.plates[keep_idx].total_rot = Quat::IDENTITY;
    state.plates[keep_idx].cells = baked_cells;
    state.plates[keep_idx].collision_damping = 0.0;
    state.plates[keep_idx].is_major = true;

    state.plates.remove(absorb_idx);
    for v in &mut state.volcanoes {
        if v.plate_id == absorb_id {
            v.plate_id = keep_id;
        }
    }
    state
        .pair_collision_myr
        .retain(|&(x, y), _| x != absorb_id && y != absorb_id);
    true
}

/// Splits a large insulating supercontinent plate along a noise-perturbed great-circle rift,
/// re-baking both halves as clean rigid plates with opposing diverging Euler impulses.
fn rift_supercontinent(
    planet: &mut PhysicalPlanet,
    state: &mut TectonicState,
    plate_id: u16,
    seed: u64,
) -> bool {
    let Some(idx) = state.plates.iter().position(|p| p.id == plate_id) else {
        return false;
    };

    let mut centroid = Vec3::ZERO;
    for (i, &pid) in planet.plate_id.iter().enumerate() {
        if pid == plate_id && planet.crust_type[i] == CrustType::Continental {
            centroid += planet.positions[i];
        }
    }
    let centroid = centroid.normalize_or_zero();
    if centroid.length_squared() < 1e-4 {
        return false;
    }

    let mut rng = ChaCha8Rng::seed_from_u64(
        seed ^ (state.rift_events as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (plate_id as u64),
    );
    let rand_vec = Vec3::new(
        rng.random_range(-1.0..=1.0),
        rng.random_range(-1.0..=1.0),
        rng.random_range(-1.0..=1.0),
    );
    let rift_normal = centroid.cross(rand_vec).normalize_or(Vec3::X);
    let rift_axis = centroid.cross(rift_normal).normalize_or(Vec3::Y);

    let new_id = state.next_plate_id;
    state.next_plate_id = state.next_plate_id.saturating_add(1);

    let n = planet.positions.len();
    let rift_noise_seed = seed.wrapping_add(state.rift_events as u64 * 919 + 4242);
    let mut keep_cells = vec![PlateCell::empty(); n];
    let mut split_cells = vec![PlateCell::empty(); n];
    let mut moved_cells = 0u32;
    let mut kept_cells = 0u32;

    for i in 0..n {
        if planet.plate_id[i] != plate_id {
            continue;
        }
        let pos = planet.positions[i];
        let noise_offset = fbm3(pos * 4.2, rift_noise_seed, 3) * 0.12;
        let signed_dist = pos.dot(rift_normal) + noise_offset;

        let mut elev = planet.elevation[i];
        if signed_dist.abs() < 0.042 {
            elev = (elev - 900.0).clamp(-2200.0, MAX_ELEVATION_M);
        }

        let cell = PlateCell::new(planet.crust_type[i], planet.crust_age[i], elev);
        if signed_dist > 0.0 {
            split_cells[i] = cell;
            moved_cells += 1;
        } else {
            keep_cells[i] = cell;
            kept_cells += 1;
        }
    }

    if moved_cells < 40 || kept_cells < 40 {
        return false;
    }

    // Commit split to world arrays.
    for i in 0..n {
        if split_cells[i].is_occupied() {
            planet.plate_id[i] = new_id;
            planet.elevation[i] = split_cells[i].elevation;
        } else if keep_cells[i].is_occupied() {
            planet.elevation[i] = keep_cells[i].elevation;
        }
    }
    for v in &mut state.volcanoes {
        if v.plate_id == plate_id {
            let vi = nearest_vertex_global(&planet.positions, &planet.neighbors, v.pos) as usize;
            v.plate_id = planet.plate_id[vi];
        }
    }

    let impulse = rift_axis * 0.0055;
    let base_omega = state.plates[idx].omega;
    state.plates[idx].omega = base_omega - impulse;
    state.plates[idx].mantle_bias = -impulse * 0.55;
    state.plates[idx].total_rot = Quat::IDENTITY;
    state.plates[idx].cells = keep_cells;
    state.plates[idx].supercontinent_age_myr = 0.0;

    let new_plate = TectonicPlate {
        id: new_id,
        center: (centroid + rift_normal * 0.35).normalize(),
        cos_bound: -1.0,
        total_rot: Quat::IDENTITY,
        omega: base_omega + impulse,
        mantle_bias: impulse * 0.55,
        is_major: true,
        cell_count: moved_cells,
        continental_cells: 0,
        collision_damping: 0.0,
        supercontinent_age_myr: 0.0,
        color_seed: ((new_id as f32) * 0.618_034 + 0.17).fract(),
        cells: split_cells,
    };
    state.plates.push(new_plate);
    true
}

/// Recomputes per-plate vertex area, continental area, centroids, and spherical bounding caps.
fn recount_plates(planet: &PhysicalPlanet, state: &mut TectonicState) {
    let max_id = state.plates.iter().map(|p| p.id as usize).max().unwrap_or(0);
    let mut idx_by_id = vec![usize::MAX; max_id + 1];
    for (idx, p) in state.plates.iter_mut().enumerate() {
        idx_by_id[p.id as usize] = idx;
        p.cell_count = 0;
        p.continental_cells = 0;
        p.cos_bound = 1.0;
    }

    let mut centroid_sums = vec![Vec3::ZERO; state.plates.len()];
    for (i, &pid) in planet.plate_id.iter().enumerate() {
        let idx = *idx_by_id.get(pid as usize).unwrap_or(&usize::MAX);
        if idx != usize::MAX {
            state.plates[idx].cell_count += 1;
            if planet.crust_type[i] == CrustType::Continental {
                state.plates[idx].continental_cells += 1;
            }
            centroid_sums[idx] += planet.positions[i];
        }
    }

    for (idx, plate) in state.plates.iter_mut().enumerate() {
        if plate.cell_count > 0 && centroid_sums[idx].length_squared() > 1e-6 {
            plate.center = centroid_sums[idx].normalize();
        }
    }

    // Compute exact bounding cap cosine with a generous angular padding margin (~6 degrees)
    // so rotated plates never miss a boundary vertex during inverse sampling.
    let mut min_dots = vec![1.0_f32; state.plates.len()];
    for (i, &pid) in planet.plate_id.iter().enumerate() {
        let idx = *idx_by_id.get(pid as usize).unwrap_or(&usize::MAX);
        if idx != usize::MAX {
            let d = planet.positions[i].dot(state.plates[idx].center);
            if d < min_dots[idx] {
                min_dots[idx] = d;
            }
        }
    }

    for (idx, plate) in state.plates.iter_mut().enumerate() {
        if plate.cell_count > 0 {
            let max_ang = min_dots[idx].clamp(-1.0, 1.0).acos() + 0.14; // +8 deg safety margin
            plate.cos_bound = if max_ang >= PI { -1.0 } else { max_ang.cos() };
        } else {
            plate.cos_bound = 2.0; // Empty plate never matches.
        }
    }
}

/// Parsons-Sclater / half-space thermal subsidence model for oceanic crust elevation (meters).
#[inline]
pub fn oceanic_subsidence_depth(crust_age_myr: f32) -> f32 {
    let clamped_age = crust_age_myr.clamp(0.0, 180.0);
    (-2450.0 - 305.0 * clamped_age.sqrt()).clamp(-6200.0, -2450.0)
}

/// Updates baseline latitude temperature with atmospheric elevation lapse rate (-6.5 °C / km).
fn refresh_temperature_with_lapse(planet: &mut PhysicalPlanet) {
    planet
        .temperature
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, temp)| {
            let (lat_deg, _) = vec3_to_lat_lon_deg(planet.positions[i]);
            let sea_level_temp = 28.0 - 0.65 * lat_deg.abs();
            let elev_km = (planet.elevation[i].max(0.0)) * 0.001;
            *temp = sea_level_temp - 6.5 * elev_km;
        });
}

/// Fast greedy spherical walk from the closest of the 12 base icosahedron roots.
#[inline]
fn nearest_vertex_global(positions: &[Vec3], neighbors: &[[u32; 6]], target: Vec3) -> u32 {
    let base_count = positions.len().min(12);
    let mut current: u32 = 0;
    let mut best_dot = positions[0].dot(target);
    for i in 1..base_count {
        let d = positions[i].dot(target);
        if d > best_dot {
            best_dot = d;
            current = i as u32;
        }
    }

    loop {
        let mut improved = false;
        let mut next = current;
        for &nbr in &neighbors[current as usize] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let d = positions[nbr as usize].dot(target);
            if d > best_dot {
                best_dot = d;
                next = nbr;
                improved = true;
            }
        }
        if !improved {
            return current;
        }
        current = next;
    }
}

/// Breadth-first graph distance (in hops) from every vertex to the nearest plate boundary.
fn compute_boundary_hops(plate_id: &[u16], neighbors: &[[u32; 6]], max_hops: u8) -> Vec<u8> {
    let n = plate_id.len();
    let mut dist = vec![u8::MAX; n];
    let mut frontier = Vec::with_capacity(n / 8);

    for i in 0..n {
        let pid = plate_id[i];
        if neighbors[i]
            .iter()
            .any(|&nbr| nbr != NO_NEIGHBOR && plate_id[nbr as usize] != pid)
        {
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
fn ordered_pair(a: u16, b: u16) -> (u16, u16) {
    if a < b { (a, b) } else { (b, a) }
}

// ----------------------------------------------------------------------------
// Deterministic 3D Smooth Value-FBM Noise (zero external state, thread-safe)
// ----------------------------------------------------------------------------

fn fbm3(mut p: Vec3, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    for oct in 0..octaves {
        sum += value_noise3(p, seed.wrapping_add(oct as u64 * 1013)) * amp;
        norm += amp;
        p *= 2.03;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

fn value_noise3(p: Vec3, seed: u64) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;

    let n000 = hash_lattice(ix, iy, iz, seed);
    let n100 = hash_lattice(ix + 1, iy, iz, seed);
    let n010 = hash_lattice(ix, iy + 1, iz, seed);
    let n110 = hash_lattice(ix + 1, iy + 1, iz, seed);
    let n001 = hash_lattice(ix, iy, iz + 1, seed);
    let n101 = hash_lattice(ix + 1, iy, iz + 1, seed);
    let n011 = hash_lattice(ix, iy + 1, iz + 1, seed);
    let n111 = hash_lattice(ix + 1, iy + 1, iz + 1, seed);

    let nx00 = n000 + (n100 - n000) * u.x;
    let nx10 = n010 + (n110 - n010) * u.x;
    let nx01 = n001 + (n101 - n001) * u.x;
    let nx11 = n011 + (n111 - n011) * u.x;

    let nxy0 = nx00 + (nx10 - nx00) * u.y;
    let nxy1 = nx01 + (nx11 - nx01) * u.y;

    nxy0 + (nxy1 - nxy0) * u.z
}

#[inline]
fn hash_lattice(x: i32, y: i32, z: i32, seed: u64) -> f32 {
    let mut h = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

/// Collects all vertex indices within `max_radius_rad` of `center` using a fast local BFS
/// starting from `start_idx` (avoids scanning the entire 40k-vertex mesh per volcano).
fn collect_local_disc(
    planet: &PhysicalPlanet,
    start_idx: usize,
    center: Vec3,
    max_radius_rad: f32,
) -> Vec<(usize, f32)> {
    let cos_limit = max_radius_rad.cos();
    let mut visited = Vec::with_capacity(96);
    let mut stack = Vec::with_capacity(64);
    let mut seen = std::collections::HashSet::with_capacity(96);

    seen.insert(start_idx);
    stack.push(start_idx);

    while let Some(u) = stack.pop() {
        let dot = planet.positions[u].dot(center).clamp(-1.0, 1.0);
        if dot < cos_limit && u != start_idx {
            continue;
        }
        let ang = dot.acos();
        visited.push((u, ang));

        for &nbr in &planet.neighbors[u] {
            if nbr != NO_NEIGHBOR {
                let ni = nbr as usize;
                if seen.insert(ni) && planet.positions[ni].dot(center) >= cos_limit {
                    stack.push(ni);
                }
            }
        }
    }
    visited
}

/// Sculpts a single volcanic edifice (Stratovolcano cone, Shield dome, or Caldera rim + crater)
/// into both `planet.elevation` and the owning plate's rigid reference `cells`.
fn sculpt_volcano_edifice(
    planet: &mut PhysicalPlanet,
    state: &mut TectonicState,
    center: Vec3,
    kind: VolcanoKind,
    strength_scale: f32,
    noise_seed: u64,
    next_plate_idx: Option<&[usize]>,
    next_ref_idx: Option<&[u32]>,
) -> f32 {
    let start_idx = nearest_vertex_global(&planet.positions, &planet.neighbors, center) as usize;
    let max_radius = match kind {
        VolcanoKind::Stratovolcano => 0.028,
        VolcanoKind::ShieldVolcano => 0.036,
        VolcanoKind::Caldera => 0.032,
    };

    let disc = collect_local_disc(planet, start_idx, center, max_radius);

    // Map plate_id -> plate index for initial-seed path where `next_plate_idx` is None.
    let mut id_to_idx: HashMap<u16, usize> = HashMap::new();
    if next_plate_idx.is_none() {
        for (idx, p) in state.plates.iter().enumerate() {
            id_to_idx.insert(p.id, idx);
        }
    }

    let mut peak_elev = planet.elevation[start_idx];

    for (vi, ang) in disc {
        let pos = planet.positions[vi];
        let crag = 0.80 + 0.35 * (1.0 - fbm3(pos * 26.0, noise_seed, 2).abs());
        let cur_z = planet.elevation[vi];

        let (dz, cap_m) = match kind {
            VolcanoKind::Stratovolcano => {
                let t = (1.0 - ang / max_radius).clamp(0.0, 1.0);
                // Steep concave stratovolcano cone (Fuji / Rainier / Cotopaxi profile).
                let profile = t.powf(1.85);
                let boost = 1450.0 * strength_scale * profile * crag;
                (boost, 8400.0)
            }
            VolcanoKind::ShieldVolcano => {
                let t = (ang / max_radius).clamp(0.0, 1.0);
                // Broad, gently sloping basaltic shield dome (Mauna Kea / Tenerife).
                let profile = (1.0 - t * t).max(0.0).powf(1.35);
                let boost = 2400.0 * strength_scale * profile * crag;
                (boost, 3850.0)
            }
            VolcanoKind::Caldera => {
                // Raised volcanic rim around r = 0.017 rad + sunken central crater bowl (< 0.010 rad)
                // so Priority-Flood hydrology naturally forms crater lakes.
                let rim_center = 0.0165_f32;
                let rim_width = 0.0095_f32;
                let rim_d = (ang - rim_center) / rim_width;
                let rim = (-0.5 * rim_d * rim_d).exp();
                let bowl = (1.0 - (ang / 0.0115).clamp(0.0, 1.0)).powf(1.6);
                let boost = (820.0 * rim * crag - 540.0 * bowl) * strength_scale;
                (boost, 4600.0)
            }
        };

        let applied_dz = if dz > 0.0 {
            if cur_z >= cap_m {
                0.0
            } else {
                let headroom = ((cap_m - cur_z) / cap_m.max(1000.0)).clamp(0.0, 1.0);
                (dz * (0.35 + 0.65 * headroom)).min(cap_m - cur_z)
            }
        } else {
            dz
        };

        if applied_dz.abs() > 0.5 {
            let new_z = (cur_z + applied_dz).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
            planet.elevation[vi] = new_z;

            if let (Some(p_idx_map), Some(ref_map)) = (next_plate_idx, next_ref_idx) {
                let pidx = p_idx_map[vi];
                if pidx != usize::MAX {
                    let ridx = ref_map[vi] as usize;
                    let cell = &mut state.plates[pidx].cells[ridx];
                    if cell.is_occupied() {
                        cell.elevation =
                            (cell.elevation + applied_dz).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
                    }
                }
            } else if let Some(&pidx) = id_to_idx.get(&planet.plate_id[vi]) {
                let cell = &mut state.plates[pidx].cells[vi];
                if cell.is_occupied() {
                    cell.elevation =
                        (cell.elevation + applied_dz).clamp(MIN_ELEVATION_M, MAX_ELEVATION_M);
                }
            }

            if new_z > peak_elev {
                peak_elev = new_z;
            }
        }
    }

    peak_elev
}

/// Seeds initial volcanic mountains at `t = 0 Myr`:
/// - Hotspot `ShieldVolcano` domes on oceanic crust and `Caldera` supervolcanoes on land.
/// - `Stratovolcano` peaks along elevated continental/plate-margin terrain for immediate
///   topographic height variation.
fn seed_initial_volcanoes(planet: &mut PhysicalPlanet, state: &mut TectonicState, seed: u64) {
    let min_cos = 0.085_f32.cos();
    let noise_seed = seed.wrapping_add(0x564F_4C43);

    // 1. Seed one active volcano over each initial deep-mantle hotspot.
    let hotspots = state.hotspots.clone();
    for hs in hotspots {
        if state
            .volcanoes
            .iter()
            .any(|v| v.pos.dot(hs.position) > min_cos)
        {
            continue;
        }
        let vi = nearest_vertex_global(&planet.positions, &planet.neighbors, hs.position) as usize;
        let kind = if planet.crust_type[vi] == CrustType::Oceanic {
            VolcanoKind::ShieldVolcano
        } else {
            VolcanoKind::Caldera
        };
        let strength = if kind == VolcanoKind::ShieldVolcano {
            1.65
        } else {
            1.0
        };
        let peak = sculpt_volcano_edifice(
            planet,
            state,
            planet.positions[vi],
            kind,
            strength,
            noise_seed,
            None,
            None,
        );
        state.volcanoes.push(Volcano {
            pos: planet.positions[vi],
            plate_id: planet.plate_id[vi],
            kind,
            activity: VolcanoActivity::Active,
            peak_elevation_m: peak,
        });
    }

    // 2. Seed stratovolcanoes along high-relief / convergent continental margins.
    let n = planet.positions.len();
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    for i in 0..n {
        if planet.crust_type[i] != CrustType::Continental || planet.elevation[i] < 550.0 {
            continue;
        }
        let pid = planet.plate_id[i];
        let near_boundary = planet.neighbors[i].iter().any(|&nbr| {
            nbr != NO_NEIGHBOR && planet.plate_id[nbr as usize] != pid
        });
        let h = hash_lattice(
            (planet.positions[i].x * 1000.0) as i32,
            (planet.positions[i].y * 1000.0) as i32,
            (planet.positions[i].z * 1000.0) as i32,
            noise_seed,
        );
        let score = planet.elevation[i]
            + if near_boundary { 900.0 } else { 0.0 }
            + h * 450.0;
        candidates.push((i, score));
    }

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let strato_min_cos = 0.11_f32.cos();
    let mut seeded_strato = 0usize;
    for (vi, _) in candidates {
        if seeded_strato >= 12 || state.volcanoes.len() >= 24 {
            break;
        }
        let pos = planet.positions[vi];
        if state
            .volcanoes
            .iter()
            .any(|v| v.pos.dot(pos) > strato_min_cos)
        {
            continue;
        }
        let peak = sculpt_volcano_edifice(
            planet,
            state,
            pos,
            VolcanoKind::Stratovolcano,
            1.05,
            noise_seed,
            None,
            None,
        );
        state.volcanoes.push(Volcano {
            pos,
            plate_id: planet.plate_id[vi],
            kind: VolcanoKind::Stratovolcano,
            activity: VolcanoActivity::Active,
            peak_elevation_m: peak,
        });
        seeded_strato += 1;
    }
}

/// Updates existing tracked volcanoes (Active/Dormant state + active cone growth) and spawns
/// new volcanic edifices over hotspots and subduction volcanic arcs.
fn update_volcanoes_step(
    planet: &mut PhysicalPlanet,
    state: &mut TectonicState,
    volcanic_arc_world: &[(usize, f32)],
    next_plate_idx: &[usize],
    next_ref_idx: &[u32],
    dt: f32,
    noise_seed: u64,
) {
    const MAX_VOLCANOES: usize = 42;
    let hotspot_active_cos = 0.068_f32.cos();
    let arc_active_cos = 0.055_f32.cos();
    let spacing_cos = 0.085_f32.cos();
    let strato_spacing_cos = 0.095_f32.cos();
    let dt_scale = (dt / 5.0).clamp(0.05, 2.0);

    // Collect positions of active volcanic-arc cells (subsampled if huge) for fast proximity checks.
    let arc_positions: Vec<Vec3> = volcanic_arc_world
        .iter()
        .map(|&(vi, _)| planet.positions[vi])
        .collect();
    let hotspots = state.hotspots.clone();

    // 1. Update existing volcanoes: prune subducted ones, refresh Active/Dormant, grow active cones.
    let existing = std::mem::take(&mut state.volcanoes);
    let mut kept = Vec::with_capacity(existing.len() + 4);

    for mut v in existing {
        let vi = nearest_vertex_global(&planet.positions, &planet.neighbors, v.pos) as usize;
        // If the volcano's crust was subducted into a deep ocean trench, retire it.
        if planet.plate_id[vi] != v.plate_id && planet.elevation[vi] < -2500.0 {
            continue;
        }
        // Keep plate ownership synced if crust was transferred.
        v.plate_id = planet.plate_id[vi];

        let near_hotspot = hotspots
            .iter()
            .any(|hs| v.pos.dot(hs.position) > hotspot_active_cos);
        let near_arc = arc_positions
            .iter()
            .any(|&ap| v.pos.dot(ap) > arc_active_cos);

        let is_active = match v.kind {
            VolcanoKind::ShieldVolcano | VolcanoKind::Caldera => near_hotspot,
            VolcanoKind::Stratovolcano => near_arc || near_hotspot,
        };
        v.activity = if is_active {
            VolcanoActivity::Active
        } else {
            VolcanoActivity::Dormant
        };

        if is_active {
            let growth = match v.kind {
                VolcanoKind::Stratovolcano => 0.20 * dt_scale,
                VolcanoKind::ShieldVolcano => 0.16 * dt_scale,
                VolcanoKind::Caldera => 0.14 * dt_scale,
            };
            let peak = sculpt_volcano_edifice(
                planet,
                state,
                v.pos,
                v.kind,
                growth,
                noise_seed,
                Some(next_plate_idx),
                Some(next_ref_idx),
            );
            v.peak_elevation_m = peak;
        } else {
            v.peak_elevation_m = planet.elevation[vi];
        }

        kept.push(v);
    }

    state.volcanoes = kept;

    // 2. Spawn new hotspot volcanoes when the previous edifice has drifted away.
    for hs in &hotspots {
        if state.volcanoes.len() >= MAX_VOLCANOES {
            break;
        }
        if state
            .volcanoes
            .iter()
            .any(|v| v.pos.dot(hs.position) > spacing_cos)
        {
            continue;
        }
        let vi = nearest_vertex_global(&planet.positions, &planet.neighbors, hs.position) as usize;
        let kind = if planet.crust_type[vi] == CrustType::Oceanic {
            VolcanoKind::ShieldVolcano
        } else {
            VolcanoKind::Caldera
        };
        let initial_strength = if kind == VolcanoKind::ShieldVolcano {
            0.85 * dt_scale.max(0.6)
        } else {
            0.65 * dt_scale.max(0.6)
        };
        let peak = sculpt_volcano_edifice(
            planet,
            state,
            planet.positions[vi],
            kind,
            initial_strength,
            noise_seed,
            Some(next_plate_idx),
            Some(next_ref_idx),
        );
        state.volcanoes.push(Volcano {
            pos: planet.positions[vi],
            plate_id: planet.plate_id[vi],
            kind,
            activity: VolcanoActivity::Active,
            peak_elevation_m: peak,
        });
    }

    // 3. Spawn new subduction-arc stratovolcanoes (up to 2 per step) with clean Poisson spacing.
    if !volcanic_arc_world.is_empty() && state.volcanoes.len() < MAX_VOLCANOES {
        let mut arc_cands: Vec<(usize, f32)> = volcanic_arc_world
            .iter()
            .copied()
            .filter(|&(vi, _)| planet.elevation[vi] > -1200.0)
            .map(|(vi, conv_strength)| {
                let p = planet.positions[vi];
                let jitter = hash_lattice(
                    (p.x * 1000.0) as i32,
                    (p.y * 1000.0) as i32,
                    (p.z * 1000.0) as i32,
                    noise_seed ^ state.step_counter,
                );
                (vi, planet.elevation[vi] + conv_strength * 400.0 + jitter * 600.0)
            })
            .collect();
        arc_cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut spawned = 0usize;
        for (vi, _) in arc_cands {
            if spawned >= 2 || state.volcanoes.len() >= MAX_VOLCANOES {
                break;
            }
            let pos = planet.positions[vi];
            if state
                .volcanoes
                .iter()
                .any(|v| v.pos.dot(pos) > strato_spacing_cos)
            {
                continue;
            }
            let peak = sculpt_volcano_edifice(
                planet,
                state,
                pos,
                VolcanoKind::Stratovolcano,
                0.75 * dt_scale.max(0.6),
                noise_seed,
                Some(next_plate_idx),
                Some(next_ref_idx),
            );
            state.volcanoes.push(Volcano {
                pos,
                plate_id: planet.plate_id[vi],
                kind: VolcanoKind::Stratovolcano,
                activity: VolcanoActivity::Active,
                peak_elevation_m: peak,
            });
            spawned += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    #[test]
    fn nnr_angular_momentum_conservation_across_steps() {
        let mut world = World::with_level_and_config(2026_0303, 4, TectonicConfig::fresh());
        let total_cells = world.physical.positions.len() as f32;

        let initial_net = world.tectonics.net_angular_momentum() / total_cells;
        assert!(
            initial_net.length() < 1e-5,
            "Initial NNR violated: net omega = {:?}",
            initial_net
        );

        for step in 0..15 {
            world.step_tectonics(3.0);
            let net = world.tectonics.net_angular_momentum() / total_cells;
            assert!(
                net.length() < 1e-5,
                "NNR violated at step {step}: net omega = {:?} (|w|={})",
                net,
                net.length()
            );
        }
    }

    #[test]
    fn tectonics_is_100_percent_deterministic_from_seed() {
        let mut a = World::with_level_and_config(999_123, 4, TectonicConfig::fresh());
        let mut b = World::with_level_and_config(999_123, 4, TectonicConfig::fresh());

        for _ in 0..8 {
            a.step_tectonics(3.0);
            b.step_tectonics(3.0);
        }

        assert_eq!(a.physical.plate_id, b.physical.plate_id);
        assert_eq!(a.physical.crust_type, b.physical.crust_type);
        assert_eq!(a.physical.elevation, b.physical.elevation);
        assert_eq!(a.physical.crust_age, b.physical.crust_age);
        assert_eq!(a.tectonics.status, b.tectonics.status);
    }

    #[test]
    fn rigid_advection_conserves_continental_area_without_smearing() {
        let mut world = World::with_level_and_config(2026_0101, 4, TectonicConfig::fresh());
        let n = world.physical.positions.len();

        let initial_cont = world
            .physical
            .crust_type
            .iter()
            .filter(|&&c| c == CrustType::Continental)
            .count();

        // Run 40 steps (120 Myr of continuous drift) and verify continental crust does NOT
        // smear/extrude across the globe (area stays bounded instead of blowing up to 80%!).
        for _ in 0..40 {
            world.step_tectonics(3.0);
        }

        let final_cont = world
            .physical
            .crust_type
            .iter()
            .filter(|&&c| c == CrustType::Continental)
            .count();

        let initial_frac = initial_cont as f32 / n as f32;
        let final_frac = final_cont as f32 / n as f32;
        assert!(
            final_frac <= initial_frac + 0.08 && final_frac >= initial_frac - 0.14,
            "Continental area drifted unrealistically (smearing/loss): {:.1}% -> {:.1}%",
            initial_frac * 100.0,
            final_frac * 100.0
        );
    }

    #[test]
    fn tectonics_produces_realistic_crust_ratio_trenches_and_mountains() {
        let mut world = World::with_level_and_config(4242, 4, TectonicConfig::fresh());
        let n = world.physical.positions.len();

        let cont_count = world
            .physical
            .crust_type
            .iter()
            .filter(|&&c| c == CrustType::Continental)
            .count();
        let cont_ratio = cont_count as f32 / n as f32;
        assert!(
            (cont_ratio - 0.32).abs() < 0.03,
            "Expected ~32% continental crust, got {:.1}%",
            cont_ratio * 100.0
        );

        let north_land = (0..n)
            .filter(|&i| world.physical.crust_type[i] == CrustType::Continental && world.physical.positions[i].y >= 0.0)
            .count();
        let south_land = cont_count.saturating_sub(north_land);
        assert!(
            north_land >= cont_count / 5 && south_land >= cont_count / 5,
            "Expected continents in both hemispheres (north={north_land}, south={south_land}, total={cont_count})"
        );

        for _ in 0..12 {
            world.step_tectonics(4.0);
        }

        let mut min_elev = f32::INFINITY;
        let mut max_elev = f32::NEG_INFINITY;
        for &z in &world.physical.elevation {
            assert!(z.is_finite());
            assert!((MIN_ELEVATION_M..=MAX_ELEVATION_M).contains(&z));
            min_elev = min_elev.min(z);
            max_elev = max_elev.max(z);
        }

        assert!(
            min_elev < -4500.0,
            "Expected deep abyssal/trench basins, min_elev = {min_elev}"
        );
        assert!(
            max_elev > 2200.0,
            "Expected uplifted mountain ranges, max_elev = {max_elev}"
        );
        assert!((world.physical.age_myr - 48.0).abs() < 1e-3);
    }

    #[test]
    fn mature_60_myr_warmup_builds_mountains_and_trenches() {
        let a = World::with_level_and_config(2026_060, 4, TectonicConfig::mature());
        let b = World::with_level_and_config(2026_060, 4, TectonicConfig::mature());

        assert_eq!(a.physical.elevation, b.physical.elevation);
        assert_eq!(a.physical.plate_id, b.physical.plate_id);
        assert!((a.physical.age_myr - 60.0).abs() < 1e-2);

        let min_elev = a.physical.elevation.iter().copied().fold(f32::INFINITY, f32::min);
        let max_elev = a.physical.elevation.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            min_elev < -4800.0,
            "Expected deep ocean trenches after 60 Myr mature warmup, got {min_elev}"
        );
        assert!(
            max_elev > 2400.0,
            "Expected mature mountain ranges after 60 Myr warmup, got {max_elev}"
        );
    }

    #[test]
    fn frozen_tectonics_does_not_mutate_planet() {
        let mut world = World::with_level_and_config(777, 4, TectonicConfig::fresh());
        world.tectonics.frozen = true;
        let before = world.physical.elevation.clone();
        world.step_tectonics(5.0);

        assert_eq!(world.tectonics.status, WilsonStatus::Frozen);
        assert_eq!(world.physical.age_myr, 0.0);
        assert_eq!(world.physical.elevation, before);
    }

    #[test]
    fn volcanoes_seed_deterministically_rotate_and_create_peak_relief() {
        let mut a = World::with_level_and_config(2026_0909, 4, TectonicConfig::fresh());
        let mut b = World::with_level_and_config(2026_0909, 4, TectonicConfig::fresh());

        assert!(
            !a.tectonics.volcanoes.is_empty(),
            "Expected initial volcanoes to be seeded at 0 Myr"
        );
        assert_eq!(a.tectonics.volcanoes.len(), b.tectonics.volcanoes.len());

        let initial_positions: Vec<Vec3> = a.tectonics.volcanoes.iter().map(|v| v.pos).collect();

        for _ in 0..10 {
            a.step_tectonics(4.0);
            b.step_tectonics(4.0);
        }

        assert_eq!(a.tectonics.volcanoes.len(), b.tectonics.volcanoes.len());
        for (va, vb) in a.tectonics.volcanoes.iter().zip(b.tectonics.volcanoes.iter()) {
            assert!((va.pos - vb.pos).length() < 1e-6);
            assert_eq!(va.kind, vb.kind);
            assert_eq!(va.activity, vb.activity);
        }

        // Verify volcanoes physically drifted with their riding plates.
        let moved_any = a
            .tectonics
            .volcanoes
            .iter()
            .zip(initial_positions.iter())
            .any(|(v, &p0)| (v.pos - p0).length() > 1e-3);
        assert!(moved_any, "Expected volcanoes to rotate with their plates");

        // Verify at least one volcanic edifice sits prominently above sea level.
        let max_volcano_peak = a
            .tectonics
            .volcanoes
            .iter()
            .map(|v| v.peak_elevation_m)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_volcano_peak > 1500.0,
            "Expected prominent volcanic peaks > 1500 m, got {max_volcano_peak}"
        );
    }

    #[test]
    fn continental_collisions_do_not_leave_deep_ocean_pits_inside_mountain_belts() {
        let mut world = World::with_level_and_config(2026_0101, 4, TectonicConfig::fresh());
        for _ in 0..35 {
            world.step_tectonics(4.0);
        }

        let n = world.physical.positions.len();
        let mut visited = vec![false; n];
        let mut trapped_deep_pockets = 0usize;
        for start in 0..n {
            if visited[start] || world.physical.elevation[start] > 0.0 {
                continue;
            }
            visited[start] = true;
            let mut comp = vec![start];
            let mut stack = vec![start];
            let mut min_z = world.physical.elevation[start];
            let mut border_elev_sum = 0.0_f32;
            let mut border_cnt = 0u32;

            while let Some(u) = stack.pop() {
                for &nbr in &world.physical.neighbors[u] {
                    if nbr == NO_NEIGHBOR {
                        continue;
                    }
                    let ni = nbr as usize;
                    if world.physical.elevation[ni] > 0.0 {
                        border_elev_sum += world.physical.elevation[ni];
                        border_cnt += 1;
                    } else if !visited[ni] {
                        visited[ni] = true;
                        comp.push(ni);
                        min_z = min_z.min(world.physical.elevation[ni]);
                        stack.push(ni);
                    }
                }
            }

            if comp.len() <= 20 && min_z < -1200.0 && border_cnt > 0 {
                let avg_border = border_elev_sum / border_cnt as f32;
                if avg_border > 700.0 {
                    trapped_deep_pockets += 1;
                }
            }
        }
        assert_eq!(
            trapped_deep_pockets, 0,
            "Found {trapped_deep_pockets} landlocked deep (-1200 m) ocean pockets trapped inside mountain belts"
        );
    }

    #[test]
    fn divergent_continental_rift_opens_ocean_without_stretching_land() {
        let mut world = World::with_level_and_config(2026_0707, 4, TectonicConfig::fresh());
        // Find the largest continental plate and force a clean supercontinent rift on it.
        let largest_pid = world
            .tectonics
            .plates
            .iter()
            .max_by_key(|p| p.continental_cells)
            .map(|p| p.id)
            .expect("Expected at least one plate");

        let rifted = rift_supercontinent(&mut world.physical, &mut world.tectonics, largest_pid, world.seed);
        assert!(rifted, "Expected rift_supercontinent to split the largest continental plate");

        let cont_before = world
            .physical
            .crust_type
            .iter()
            .filter(|&&c| c == CrustType::Continental)
            .count();

        // Drift apart for 20 steps (60 Myr) — the opening rift must birth oceanic crust,
        // NOT extrude/stretch continental land across the gap!
        for _ in 0..20 {
            world.step_tectonics(3.0);
        }

        let cont_after = world
            .physical
            .crust_type
            .iter()
            .filter(|&&c| c == CrustType::Continental)
            .count();

        let growth_ratio = cont_after as f32 / cont_before.max(1) as f32;
        assert!(
            growth_ratio <= 1.08,
            "Divergent rift stretched/extruded continental crust ({cont_before} -> {cont_after}, {:.1}%)",
            (growth_ratio - 1.0) * 100.0
        );
    }
}
