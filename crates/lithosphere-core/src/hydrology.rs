//! Two-pass watershed hydrology: Priority-Flood depression filling, freshwater & endorheic lakes,
//! rainfall-weighted flux accumulation, Stream Power valley erosion, and slope-aware meandering
//! vector river extraction (ARCHITECTURE.md §4.4).

use crate::sphere::{NO_NEIGHBOR, vec3_to_lat_lon};
use crate::world::PhysicalPlanet;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f32::consts::PI;

/// Hydrology & erosion configuration parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HydrologyConfig {
    /// Hydraulic + thermal valley erosion intensity (`0.0 ..= 1.0`, default `0.45`).
    pub erosion_strength: f32,
    /// Sea level offset in meters (`-1000.0 ..= +1000.0`, default `0.0`).
    pub sea_level_offset_m: f32,
    /// Minimum accumulated rainfall flux required to extract a visible river polyline.
    pub river_flux_threshold: f32,
}

impl Default for HydrologyConfig {
    fn default() -> Self {
        Self {
            erosion_strength: 0.45,
            sea_level_offset_m: 0.0,
            river_flux_threshold: 6_400.0,
        }
    }
}

/// Cell area normalization relative to Level-6 (`40,962` vertices = `1.0`).
/// Level 7 has 4x more vertices per km², so scaling per-cell runoff by `0.25` keeps physical
/// river discharge (`flux`), extraction thresholds, widths, and GPU zoom LOD identical across
/// Level 6 and Level 7!
#[inline]
fn cell_area_scale(level: u8) -> f32 {
    if level >= 6 {
        4.0_f32.powi(6 - level as i32)
    } else {
        1.0
    }
}

/// A single vertex along a smooth meandering river polyline.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RiverPoint {
    pub pos: Vec3,
    pub lat_rad: f32,
    pub lon_rad: f32,
    /// Local rainfall-weighted water discharge (`flux`) for dynamic width (`sqrt(flux)`) & LOD.
    pub flux: f32,
}

/// An extracted river polyline (pinned at confluences and river mouths so tributaries never detach).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiverPolyline {
    pub points: Vec<RiverPoint>,
    /// Maximum discharge along this branch (for zoom-based tributary LOD filtering).
    pub max_flux: f32,
    /// Strahler stream order of this branch (`1` = headwater tributary, `2+` = combined river / mainstem).
    pub stream_order: u8,
}

/// Hydrology outputs preserved alongside `PhysicalPlanet` for rendering & export.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HydrologyData {
    /// Additive hydraulic + thermal erosion delta applied non-destructively (meters).
    pub erosion_deltas: Vec<f32>,
    /// Per-cell lake mask (`true` on freshwater lakes AND landlocked below-sea-level inland seas).
    pub is_lake: Vec<bool>,
    /// Water depth in meters for lake / inland-sea cells (`0.0` on dry land and connected ocean).
    pub lake_depth_m: Vec<f32>,
    /// Continuous signed waterline height (meters) for above-sea-level highland lakes:
    /// `> 0.0` inside highland lakes (exact depth below lake surface), `< 0.0` on surrounding dry
    /// rim slopes (`water_surface - terrain_elev`) so shorelines interpolate smoothly at `0.0`
    /// just like ocean/inland-sea coastlines!
    #[serde(default)]
    pub lake_shore_sdf: Vec<f32>,
    /// Extracted vector river polylines with slope-aware meandering & pinned confluences.
    pub rivers: Vec<RiverPolyline>,
}

/// Min-heap entry for Priority-Flood depression filling (deterministic tie-breaking by `cell`).
#[derive(Clone, Copy)]
struct FloodEntry {
    elev: f32,
    cell: u32,
}

impl PartialEq for FloodEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cell == other.cell && self.elev.to_bits() == other.elev.to_bits()
    }
}
impl Eq for FloodEntry {}

impl Ord for FloodEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so `BinaryHeap` acts as a min-heap on elevation.
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| other.cell.cmp(&self.cell))
    }
}
impl PartialOrd for FloodEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// **Hydrology Pass 1 (runs BEFORE Climate):**
/// Fills noise pits via Priority-Flood, routes base drainage, and carves realistic valleys
/// with Stream Power hydraulic + thermal erosion while respecting `locked_cells`.
///
/// Updates `planet.elevation` in-place and returns the non-destructive `erosion_deltas`.
pub fn run_hydrology_pass_1(
    planet: &mut PhysicalPlanet,
    locked_cells: &[bool],
    config: HydrologyConfig,
) -> Vec<f32> {
    let n = planet.positions.len();
    let mut erosion_deltas = vec![0.0_f32; n];
    let strength = config.erosion_strength.clamp(0.0, 1.0);
    if strength <= 0.005 || n == 0 {
        return erosion_deltas;
    }

    let sea_level = config.sea_level_offset_m;
    let iterations = 4usize;
    let step_k = 0.055 * strength;

    for _iter in 0..iterations {
        let (filled, _) = priority_flood_fill(&planet.elevation, &planet.neighbors, sea_level);
        let flow_dir = compute_steepest_flow_dir(&filled, &planet.elevation, &planet.neighbors, sea_level);

        // Area-normalized runoff for Pass 1 base valley carving (consistent across L6 & L7).
        let unit_rain = vec![cell_area_scale(planet.level); n];
        let flux = accumulate_flux(&filled, &flow_dir, &unit_rain, sea_level);

        let mut step_delta = vec![0.0_f32; n];
        for i in 0..n {
            if locked_cells.get(i).copied().unwrap_or(false) {
                continue;
            }
            let z = planet.elevation[i];
            if z <= sea_level {
                continue;
            }
            let down = flow_dir[i];
            if down == NO_NEIGHBOR {
                continue;
            }
            let z_down = planet.elevation[down as usize];
            let drop = (z - z_down).max(0.0);
            if drop <= 0.5 {
                continue;
            }

            // Stream Power law: delta_z ∝ -flux^m * slope^n (m = 0.45, n = 0.85).
            let dist = planet.positions[i]
                .distance(planet.positions[down as usize])
                .max(1e-4);
            let slope = (drop / (dist * 6371.0)).clamp(0.0, 2.5); // km/km dimensionless slope
            let incise = (step_k * flux[i].powf(0.45) * slope.powf(0.85) * 420.0)
                .min(drop * 0.42)
                .min(380.0);
            step_delta[i] -= incise;
        }

        // Light thermal talus relaxation (softens unstable steep cliffs into natural foothills).
        let thermal_k = 0.08 * strength;
        for i in 0..n {
            if locked_cells.get(i).copied().unwrap_or(false) {
                continue;
            }
            let z = planet.elevation[i];
            if z <= sea_level {
                continue;
            }
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr != NO_NEIGHBOR {
                    sum += planet.elevation[nbr as usize];
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let avg = sum / cnt;
                let diff = avg - z;
                if diff.abs() > 140.0 {
                    step_delta[i] += diff * thermal_k;
                }
            }
        }

        for i in 0..n {
            if step_delta[i] != 0.0 {
                // Keep carved coastal valleys from accidentally drowning flat coastal plains below sea level.
                let new_z = (planet.elevation[i] + step_delta[i]).clamp(-11_000.0, 9_000.0);
                let applied = new_z - planet.elevation[i];
                planet.elevation[i] = new_z;
                erosion_deltas[i] += applied;
            }
        }
    }

    erosion_deltas
}

/// Computes per-vertex inland lake evaporation weights (`0.0` on dry land/ocean, `0.16..1.0`
/// on above-sea-level lakes scaled by connected basin area normalized to Level 6).
///
/// Called between Hydrology Pass 1 and Climate so large inland lakes generate realistic
/// lake-effect rainfall and greener downwind shores.
pub fn compute_inland_lake_weights(planet: &PhysicalPlanet, sea_level: f32) -> Vec<f32> {
    let n = planet.positions.len();
    if n == 0 {
        return Vec::new();
    }
    let (filled, _) = priority_flood_fill(&planet.elevation, &planet.neighbors, sea_level);
    let mut is_inland_lake = vec![false; n];
    for i in 0..n {
        if planet.elevation[i] > sea_level && filled[i] - planet.elevation[i] > 18.0 {
            is_inland_lake[i] = true;
        }
    }

    let area_scale = cell_area_scale(planet.level);
    let mut weights = vec![0.0_f32; n];
    let mut visited = vec![false; n];

    for start in 0..n {
        if !is_inland_lake[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        let mut comp = vec![start];
        let mut stack = vec![start];
        while let Some(u) = stack.pop() {
            for &nbr in &planet.neighbors[u] {
                if nbr != NO_NEIGHBOR {
                    let ni = nbr as usize;
                    if is_inland_lake[ni] && !visited[ni] {
                        visited[ni] = true;
                        comp.push(ni);
                        stack.push(ni);
                    }
                }
            }
        }
        let l6_area = comp.len() as f32 * area_scale;
        // Scale smoothly: small ponds (~1-2 L6 cells) get ~0.22, huge inland seas (>= 22 L6 cells) reach 1.0.
        let w = (l6_area / 22.0).sqrt().clamp(0.16, 1.0);
        for &ci in &comp {
            weights[ci] = w;
        }
    }

    weights
}

/// **Hydrology Pass 2 (runs AFTER Climate):**
/// Runs Priority-Flood depression filling, detects freshwater & endorheic lakes,
/// routes rainfall-weighted discharge (`planet.flux`), applies light rainfall-driven river
/// valley polish, and extracts smooth slope-aware meandering vector river polylines!
pub fn run_hydrology_pass_2(
    planet: &mut PhysicalPlanet,
    locked_cells: &[bool],
    seed: u64,
    config: HydrologyConfig,
    mut erosion_deltas: Vec<f32>,
) -> HydrologyData {
    let n = planet.positions.len();
    let sea_level = config.sea_level_offset_m;

    // 1. Priority-Flood depression filling on TRUE terrain elevation to detect real lake bowls.
    let (true_filled, depth) = priority_flood_fill(&planet.elevation, &planet.neighbors, sea_level);

    // 2. Build a micro-relief perturbed routing elevation on dry non-lake land to break the
    //    icosphere's 60° hex-lattice symmetry on smooth plains (causing adjacent rows to capture
    //    each other into organic dendritic basins instead of parallel comb lines!).
    //    Re-running Priority-Flood on `routing_elev` guarantees the drainage graph is 100% acyclic.
    let routing_elev = build_micro_relief_routing_elev(
        &planet.positions,
        &planet.elevation,
        &depth,
        sea_level,
        seed,
    );
    let (filled_routing, _) = priority_flood_fill(&routing_elev, &planet.neighbors, sea_level);

    // 3. Organic steepest-descent flow tree (strictly downhill on `filled_routing` => loop-free).
    let mut flow_dir = compute_organic_flow_dir(
        &filled_routing,
        &planet.elevation,
        &planet.neighbors,
        sea_level,
        seed,
    );

    // 4. Area-normalized rainfall + alpine snowmelt runoff accumulation (`flux`) along `filled_routing`.
    //    Scaling each cell's runoff by `cell_area_scale` (`1.0` at L6, `0.25` at L7) guarantees
    //    `flux` represents true physical watershed discharge independent of mesh subdivision!
    let area_scale = cell_area_scale(planet.level);
    let effective_runoff: Vec<f32> = (0..n)
        .map(|i| {
            let z = planet.elevation[i];
            if z <= sea_level {
                0.0
            } else {
                let alpine_boost = 1.0 + 0.90 * ((z - 650.0) / 2100.0).clamp(0.0, 1.0);
                planet.rainfall[i].max(0.0) * alpine_boost * area_scale
            }
        })
        .collect();
    let flux = accumulate_flux(&filled_routing, &flow_dir, &effective_runoff, sea_level);

    // 4b. Classify connected global oceans vs. landlocked below-sea-level inland seas & highland
    //     lakes using WHOLE-BASIN topography (never carving basins into 1-cell hex stick figures!).
    let connected_ocean = find_connected_oceans(&planet.elevation, &planet.neighbors, sea_level);

    let mut is_lake = vec![false; n];
    let mut lake_depth_m = vec![0.0_f32; n];
    let mut highland_candidate = vec![false; n];

    for i in 0..n {
        if planet.elevation[i] <= sea_level {
            if !connected_ocean[i] {
                // Landlocked below-sea-level basin (Caspian / Dead Sea style trapped sea -> inland sea).
                is_lake[i] = true;
                lake_depth_m[i] = (sea_level - planet.elevation[i]).max(20.0);
                flow_dir[i] = NO_NEIGHBOR;
            }
            continue;
        }
        // Candidate highland depression bowl right out to its natural 0 m shoreline (`depth > 0.5 m`),
        // filtered per-basin below by depth & inflow so we never create a hard 30 m step cliff at the shore!
        if depth[i] > 0.5 {
            highland_candidate[i] = true;
        }
    }

    // Group highland depression bowls into connected components and filter per-BASIN:
    // require real basin depth (`max_depth >= 35 m`), inflow (`max_flux >= 1600`), and real 2D width.
    let area_mult = (1.0 / cell_area_scale(planet.level)).round() as usize;
    let min_highland_lake_cells = (3 * area_mult).min(36);
    let mut highland_lake = vec![false; n];
    {
        let mut visited = vec![false; n];
        let mut stack = Vec::new();
        for start in 0..n {
            if visited[start] || !highland_candidate[start] {
                continue;
            }
            visited[start] = true;
            let mut comp = Vec::new();
            stack.push(start);
            let mut max_basin_flux = 0.0_f32;
            let mut max_basin_depth = 0.0_f32;
            let mut abs_lat_sum = 0.0_f32;
            let mut elev_sum = 0.0_f32;
            let mut rain_sum = 0.0_f32;
            while let Some(u) = stack.pop() {
                comp.push(u);
                max_basin_flux = max_basin_flux.max(flux[u]);
                max_basin_depth = max_basin_depth.max(depth[u]);
                abs_lat_sum += planet.positions[u].y.clamp(-1.0, 1.0).asin().abs().to_degrees();
                elev_sum += planet.elevation[u] - sea_level;
                rain_sum += planet.rainfall[u];
                for &nbr in &planet.neighbors[u] {
                    if nbr != NO_NEIGHBOR {
                        let ni = nbr as usize;
                        if !visited[ni] && highland_candidate[ni] {
                            visited[ni] = true;
                            stack.push(ni);
                        }
                    }
                }
            }
            let cnt_f = comp.len().max(1) as f32;
            let avg_abs_lat = abs_lat_sum / cnt_f;
            let avg_elev = elev_sum / cnt_f;
            let avg_rain = rain_sum / cnt_f;
            // High-latitude humid continental shields (Finland / Canadian Shield) retain denser
            // clusters of shallower glacial-scour lakes than warm temperate plains.
            let is_glacial_shield = (52.0..=73.0).contains(&avg_abs_lat)
                && avg_elev < 550.0
                && avg_rain >= 340.0;
            let req_cells = if is_glacial_shield {
                (min_highland_lake_cells / 2).max(4)
            } else {
                min_highland_lake_cells
            };
            let req_depth = if is_glacial_shield { 18.0 } else { 35.0 };
            let req_flux = if is_glacial_shield { 750.0 } else { 1_600.0 };
            if comp.len() >= req_cells && max_basin_depth >= req_depth && max_basin_flux >= req_flux
            {
                for &u in &comp {
                    highland_lake[u] = true;
                }
            }
        }

        // Iteratively trim 1-cell-wide dead-end stick arms (`< 2` lake neighbors) so lakes keep
        // broad, natural rounded shapes instead of hex-grid circuit corridors.
        for _pass in 0..4 {
            let prev = highland_lake.clone();
            let mut trimmed_any = false;
            for i in 0..n {
                if !prev[i] {
                    continue;
                }
                let nbr_lakes = planet.neighbors[i]
                    .iter()
                    .filter(|&&nbr| nbr != NO_NEIGHBOR && prev[nbr as usize])
                    .count();
                if nbr_lakes < 2 {
                    highland_lake[i] = false;
                    trimmed_any = true;
                }
            }
            if !trimmed_any {
                break;
            }
        }

        // Verify surviving highland lake components still have >= 3 cells & a genuine 2D core.
        visited.fill(false);
        for start in 0..n {
            if visited[start] || !highland_lake[start] {
                continue;
            }
            visited[start] = true;
            let mut comp = Vec::new();
            stack.push(start);
            let mut has_2d_core = false;
            while let Some(u) = stack.pop() {
                comp.push(u);
                let nbr_lakes = planet.neighbors[u]
                    .iter()
                    .filter(|&&nbr| nbr != NO_NEIGHBOR && highland_lake[nbr as usize])
                    .count();
                if nbr_lakes >= 3 {
                    has_2d_core = true;
                }
                for &nbr in &planet.neighbors[u] {
                    if nbr != NO_NEIGHBOR {
                        let ni = nbr as usize;
                        if !visited[ni] && highland_lake[ni] {
                            visited[ni] = true;
                            stack.push(ni);
                        }
                    }
                }
            }
            if comp.len() < 3 || !has_2d_core {
                for &u in &comp {
                    highland_lake[u] = false;
                }
            }
        }
    }

    // Build a truly continuous, smooth signed waterline field (`lake_shore_sdf`) for highland lakes:
    // - Each surviving lake bowl gets its constant spill-plane elevation `W_spill` (minimum `true_filled`),
    //   so `W_spill - elevation` transitions smoothly through `0.0` across the shoreline just like
    //   `sea_level - elevation` does on oceans & below-sea-level inland seas (zero artificial step cliff!).
    // - Propagate `W_spill` across a 3-ring dry halo around every lake so triangles bordering the shore
    //   never interpolate against a `-500 m` background cliff.
    // - Apply 2 light Laplacian smoothing passes strictly along the shoreline band to eliminate any
    //   residual icosphere hex-corner kinks on gentle plains.
    let mut lake_shore_sdf = vec![-500.0_f32; n];
    let mut surf_elev = vec![f32::NAN; n];
    let mut ring_dist = vec![u8::MAX; n];
    {
        let mut visited = vec![false; n];
        let mut stack = Vec::new();
        for start in 0..n {
            if visited[start] || !highland_lake[start] {
                continue;
            }
            visited[start] = true;
            let mut comp = Vec::new();
            let mut min_filled = f32::INFINITY;
            stack.push(start);
            while let Some(u) = stack.pop() {
                comp.push(u);
                min_filled = min_filled.min(true_filled[u]);
                for &nbr in &planet.neighbors[u] {
                    if nbr != NO_NEIGHBOR {
                        let ni = nbr as usize;
                        if !visited[ni] && highland_lake[ni] {
                            visited[ni] = true;
                            stack.push(ni);
                        }
                    }
                }
            }
            for &u in &comp {
                surf_elev[u] = min_filled;
                ring_dist[u] = 0;
                lake_shore_sdf[u] = (min_filled - planet.elevation[u]).max(0.5);
            }
        }
    }

    // Propagate basin water surface across a 3-ring dry land halo (`ring 1, 2, 3`).
    let mut frontier: Vec<usize> = (0..n).filter(|&i| ring_dist[i] == 0).collect();
    for ring in 1u8..=3 {
        let mut next_frontier = Vec::new();
        let mut candidates = Vec::new();
        for &u in &frontier {
            for &nbr in &planet.neighbors[u] {
                if nbr == NO_NEIGHBOR {
                    continue;
                }
                let ni = nbr as usize;
                if ring_dist[ni] == u8::MAX && planet.elevation[ni] > sea_level && !is_lake[ni] {
                    ring_dist[ni] = ring;
                    candidates.push(ni);
                }
            }
        }
        for &j in &candidates {
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for &nbr in &planet.neighbors[j] {
                if nbr != NO_NEIGHBOR {
                    let ni = nbr as usize;
                    if ring_dist[ni] < ring && surf_elev[ni].is_finite() {
                        sum += surf_elev[ni];
                        cnt += 1.0;
                    }
                }
            }
            if cnt > 0.0 {
                let w_surf = sum / cnt;
                surf_elev[j] = w_surf;
                // Keep real continuous dry-slope elevation (`W_spill - elev`), clamped <= -0.5
                // so trimmed arms or lower neighboring valleys never create false outside lakes.
                lake_shore_sdf[j] = (w_surf - planet.elevation[j]).clamp(-500.0, -0.5);
                next_frontier.push(j);
            }
        }
        frontier = next_frontier;
    }

    // Mark the 2-ring shoreline band (lake edge + rings 1..2) for gentle SDF contour smoothing.
    let mut shore_band = vec![false; n];
    for i in 0..n {
        if ring_dist[i] == 1 || ring_dist[i] == 2 {
            shore_band[i] = true;
        } else if ring_dist[i] == 0 {
            let near_dry = planet.neighbors[i].iter().any(|&nbr| {
                nbr != NO_NEIGHBOR && (ring_dist[nbr as usize] == 1 || ring_dist[nbr as usize] == 2)
            });
            if near_dry {
                shore_band[i] = true;
            }
        }
    }
    for _pass in 0..2 {
        let prev = lake_shore_sdf.clone();
        for i in 0..n {
            if !shore_band[i] {
                continue;
            }
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for &nbr in &planet.neighbors[i] {
                if nbr != NO_NEIGHBOR {
                    let ni = nbr as usize;
                    if ring_dist[ni] <= 3 {
                        sum += prev[ni];
                        cnt += 1.0;
                    }
                }
            }
            if cnt > 0.0 {
                let avg = sum / cnt;
                lake_shore_sdf[i] = prev[i] * 0.56 + avg * 0.44;
            }
        }
    }

    // Synchronize highland `is_lake` and `lake_depth_m` with the smoothed `lake_shore_sdf > 0.0`
    // contour so rivers, labels, and GPU rendering all agree to exact sub-pixel shoreline precision!
    for i in 0..n {
        if planet.elevation[i] > sea_level && lake_shore_sdf[i] > 0.0 {
            is_lake[i] = true;
            lake_depth_m[i] = lake_shore_sdf[i];
            // Endorheic basin check: arid basins with modest inflow terminate inside the lake.
            if planet.rainfall[i] < 240.0 && flux[i] < 3200.0 {
                flow_dir[i] = NO_NEIGHBOR;
            }
        }
    }

    // 4c. Eliminate standalone 1-cell geometric hexagon pits on below-sea-level inland seas too.
    let raw_is_lake = is_lake.clone();
    for i in 0..n {
        if !raw_is_lake[i] {
            continue;
        }
        let has_lake_neighbor = planet.neighbors[i]
            .iter()
            .any(|&nbr| nbr != NO_NEIGHBOR && raw_is_lake[nbr as usize]);
        if !has_lake_neighbor {
            is_lake[i] = false;
            lake_depth_m[i] = 0.0;
            lake_shore_sdf[i] = -500.0;
            if planet.elevation[i] <= sea_level
                && !connected_ocean[i]
                && !locked_cells.get(i).copied().unwrap_or(false)
            {
                let target_z = sea_level + 14.0;
                let applied = target_z - planet.elevation[i];
                planet.elevation[i] = target_z;
                if let Some(d) = erosion_deltas.get_mut(i) {
                    *d += applied;
                }
            }
        }
    }

    // 5. Light rainfall-weighted valley polish (respecting `locked_cells`).
    let polish_k = 0.025 * config.erosion_strength.clamp(0.0, 1.0);
    if polish_k > 1e-4 {
        for i in 0..n {
            if locked_cells.get(i).copied().unwrap_or(false)
                || planet.elevation[i] <= sea_level
                || is_lake[i]
            {
                continue;
            }
            let down = flow_dir[i];
            if down == NO_NEIGHBOR {
                continue;
            }
            let drop = (planet.elevation[i] - planet.elevation[down as usize]).max(0.0);
            if drop > 2.0 && flux[i] > 1500.0 {
                let incise = (polish_k * (flux[i] / 1000.0).powf(0.45) * drop.min(800.0) * 0.25)
                    .min(drop * 0.28)
                    .min(180.0);
                let next_z = (planet.elevation[i] - incise).max(sea_level + 2.0);
                let applied = next_z - planet.elevation[i];
                planet.elevation[i] = next_z;
                if let Some(d) = erosion_deltas.get_mut(i) {
                    *d += applied;
                }
            }
        }
    }

    // Since `flux` is area-normalized (`1.0` at L6, `0.25` at L7), the physical discharge
    // threshold stays identical across subdivision levels!
    let threshold = config.river_flux_threshold;

    // 6. Extract connected hierarchical river networks (mainstems + branching tributaries)
    //    traced all the way up into highland/mountain headwaters with exact shoreline mouths.
    let rivers = extract_vector_rivers(
        planet,
        &flow_dir,
        &flux,
        &is_lake,
        &lake_shore_sdf,
        sea_level,
        threshold,
        seed,
    );

    planet.flow_dir = flow_dir;
    planet.flux = flux;

    HydrologyData {
        erosion_deltas,
        is_lake,
        lake_depth_m,
        lake_shore_sdf,
        rivers,
    }
}

/// Identifies true connected oceanic basins (`elevation <= sea_level`) via BFS connected components.
/// Any tiny landlocked below-sea-level pocket (< 2% of total water cells and < 48 cells) is
/// classified as an inland sea / endorheic lake instead of Ocean!
fn find_connected_oceans(
    elevation: &[f32],
    neighbors: &[[u32; 6]],
    sea_level: f32,
) -> Vec<bool> {
    let n = elevation.len();
    let mut visited = vec![false; n];
    let mut is_ocean = vec![false; n];
    let mut total_water = 0usize;
    let mut components: Vec<Vec<usize>> = Vec::new();

    for start in 0..n {
        if visited[start] || elevation[start] > sea_level {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &nbr in &neighbors[u] {
                if nbr != NO_NEIGHBOR {
                    let ni = nbr as usize;
                    if !visited[ni] && elevation[ni] <= sea_level {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
        total_water += comp.len();
        components.push(comp);
    }

    let min_ocean_cells = (total_water / 45).max(16);
    for comp in components {
        if comp.len() >= min_ocean_cells {
            for idx in comp {
                is_ocean[idx] = true;
            }
        }
    }

    is_ocean
}

/// Priority-Flood algorithm (Barnes 2014) on the spherical icosphere graph.
/// Returns `(filled_elevation, depression_depth)` guaranteed to have no trapped pits.
pub fn priority_flood_fill(
    elevation: &[f32],
    neighbors: &[[u32; 6]],
    sea_level: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = elevation.len();
    let mut filled = elevation.to_vec();
    let mut depth = vec![0.0_f32; n];
    let mut visited = vec![false; n];
    let mut heap = BinaryHeap::with_capacity(n / 2);

    // Seed heap with all ocean cells (and coastal shoreline boundary).
    for (i, &z) in elevation.iter().enumerate() {
        if z <= sea_level {
            visited[i] = true;
            filled[i] = z;
            heap.push(FloodEntry {
                elev: z,
                cell: i as u32,
            });
        }
    }

    // Fallback for all-land worlds (zero ocean): seed lowest global vertex.
    if heap.is_empty() && n > 0 {
        let (min_idx, &min_z) = elevation
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        visited[min_idx] = true;
        heap.push(FloodEntry {
            elev: min_z,
            cell: min_idx as u32,
        });
    }

    // Tiny epsilon per hop guarantees a strict downhill gradient across flat filled lake plains.
    const EPS_SLOPE: f32 = 0.02;

    while let Some(FloodEntry { elev, cell }) = heap.pop() {
        for &nbr in &neighbors[cell as usize] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let ni = nbr as usize;
            if visited[ni] {
                continue;
            }
            visited[ni] = true;
            let raw_z = elevation[ni];
            let min_allowed = elev + EPS_SLOPE;
            if raw_z < min_allowed {
                filled[ni] = min_allowed;
                depth[ni] = (min_allowed - raw_z).max(0.0);
            } else {
                filled[ni] = raw_z;
            }
            heap.push(FloodEntry {
                elev: filled[ni],
                cell: nbr,
            });
        }
    }

    (filled, depth)
}

/// Builds a micro-relief perturbed elevation field strictly for drainage routing on dry non-lake
/// land. Smooth tectonic slopes on a regular 6-neighbor icosphere otherwise lock flow onto exact
/// 60° lattice rails; adding coherent 2-octave spherical valley swales (~165 m broad + ~95 m fine)
/// causes adjacent streams to capture each other into natural dendritic watersheds while preserving
/// mountain divides, ocean coastlines, and real Priority-Flood lakes untouched.
fn build_micro_relief_routing_elev(
    positions: &[Vec3],
    raw_elev: &[f32],
    lake_depth: &[f32],
    sea_level: f32,
    seed: u64,
) -> Vec<f32> {
    let n = positions.len();
    let mut routing = raw_elev.to_vec();
    let phase1 = Vec3::new(
        hash_signed(seed ^ 0x1357_9BDF) * 11.3,
        hash_signed(seed ^ 0x2468_ACE0) * 11.3,
        hash_signed(seed ^ 0x369C_F147) * 11.3,
    );
    let phase2 = Vec3::new(
        hash_signed(seed ^ 0x5A5A_1234) * 17.7,
        hash_signed(seed ^ 0xA5A5_5678) * 17.7,
        hash_signed(seed ^ 0xC3C3_9ABC) * 17.7,
    );

    for i in 0..n {
        let z = raw_elev[i];
        // Leave ocean cells and real topographic lake depressions completely unaltered.
        if z <= sea_level || lake_depth[i] > 45.0 {
            continue;
        }
        let p = positions[i];
        let broad = smooth_sphere_wave(p, 11.5, phase1);
        let fine = smooth_sphere_wave(p, 26.0, phase2);
        // Taper micro-relief on high mountain ranges so rivers still obey major tectonic divides.
        let mountain_taper = 1.0 - ((z - 1800.0) / 3200.0).clamp(0.0, 0.58);
        let relief_m = (broad * 175.0 + fine * 95.0) * mountain_taper;
        routing[i] = (z + relief_m).max(sea_level + 1.0);
    }

    routing
}

/// Smooth, isotropic, seedable 3D trigonometric wave field on the unit sphere in `[-1, +1]`
/// (zero axis-alignment with icosphere 60° edges).
#[inline]
fn smooth_sphere_wave(p: Vec3, freq: f32, phase: Vec3) -> f32 {
    let q = p * freq + phase;
    let a = (q.x * 1.13 + q.y * 0.71 - q.z * 0.53).sin() * (q.y * 0.97 + q.z * 1.19).cos();
    let b = (q.z * 1.07 - q.x * 0.83 + q.y * 0.61).sin() * (q.x * 0.89 - q.z * 1.03).cos();
    let c = (q.y * 1.21 - q.z * 0.67 - q.x * 0.79).sin() * (q.z * 0.73 + q.x * 1.11).cos();
    (a + b + c) * (1.0 / 3.0)
}

/// Assigns every land cell to a strictly downhill neighbor on `filled_routing` elevation with a
/// subtle deterministic edge-drop jitter (`±24%`) to eliminate 60° hex-lattice lock.
/// Because EVERY chosen edge satisfies `filled_routing[next] < filled_routing[curr]`,
/// the resulting drainage forest is mathematically guaranteed 100% acyclic!
fn compute_organic_flow_dir(
    filled: &[f32],
    raw_elev: &[f32],
    neighbors: &[[u32; 6]],
    sea_level: f32,
    seed: u64,
) -> Vec<u32> {
    let n = filled.len();
    let mut flow_dir = vec![NO_NEIGHBOR; n];

    for i in 0..n {
        if raw_elev[i] <= sea_level {
            continue;
        }
        let z_i = filled[i];
        let mut best_nbr = NO_NEIGHBOR;
        let mut best_score = 0.0_f32;

        for &nbr in &neighbors[i] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let ni = nbr as usize;
            let drop = z_i - filled[ni];
            if drop <= 0.0 {
                continue;
            }
            let edge_key = ((i as u64).wrapping_mul(0x9E37_79B9) ^ (nbr as u64).wrapping_mul(0x85EB_CA6B))
                ^ seed;
            let jitter = 1.0 + 0.24 * hash_signed(edge_key);
            let score = drop * jitter;
            if score > best_score || (score == best_score && best_nbr != NO_NEIGHBOR && nbr < best_nbr) {
                best_score = score;
                best_nbr = nbr;
            }
        }

        flow_dir[i] = best_nbr;
    }

    flow_dir
}

/// Assigns every land cell to its steepest downhill neighbor on `filled` elevation,
/// guaranteeing a strictly acyclic (loop-free) drainage forest terminating at the ocean.
fn compute_steepest_flow_dir(
    filled: &[f32],
    raw_elev: &[f32],
    neighbors: &[[u32; 6]],
    sea_level: f32,
) -> Vec<u32> {
    let n = filled.len();
    let mut flow_dir = vec![NO_NEIGHBOR; n];

    for i in 0..n {
        if raw_elev[i] <= sea_level {
            continue;
        }
        let z_i = filled[i];
        let mut best_nbr = NO_NEIGHBOR;
        let mut best_z = z_i;

        for &nbr in &neighbors[i] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let ni = nbr as usize;
            let z_n = filled[ni];
            if z_n < best_z || (z_n == best_z && best_nbr != NO_NEIGHBOR && nbr < best_nbr) {
                best_z = z_n;
                best_nbr = nbr;
            }
        }

        flow_dir[i] = best_nbr;
    }

    flow_dir
}

/// Sorts land cells highest-to-lowest on `filled` elevation and accumulates `local_runoff`
/// downstream along `flow_dir`.
fn accumulate_flux(
    filled: &[f32],
    flow_dir: &[u32],
    local_runoff: &[f32],
    sea_level: f32,
) -> Vec<f32> {
    let n = filled.len();
    let mut order: Vec<u32> = (0..n as u32)
        .filter(|&i| filled[i as usize] > sea_level)
        .collect();
    order.sort_unstable_by(|&a, &b| {
        filled[b as usize]
            .total_cmp(&filled[a as usize])
            .then_with(|| a.cmp(&b))
    });

    let mut flux = vec![0.0_f32; n];
    for &i in &order {
        let idx = i as usize;
        flux[idx] += local_runoff[idx].max(0.0);
        let down = flow_dir[idx];
        if down != NO_NEIGHBOR {
            flux[down as usize] += flux[idx];
        }
    }

    flux
}

/// Extracts hierarchical dendritic vector river networks (mainstems + branching tributaries):
/// 1. Identifies major watersheds whose outlet discharge exceeds `trunk_threshold`.
/// 2. Traces upstream inside every qualifying watershed to extract multi-order tributaries down
///    to `tributary_threshold` so rivers form real branching networks instead of single lines.
/// 3. Interpolates river mouths & lake outlets onto the exact `elev == sea_level` /
///    `lake_depth == 24 m` shoreline contour so rivers never overshoot into water or leave gaps.
/// 4. Pins confluences with each tributary's own arriving discharge (no trumpet flaring) and
///    applies slope-aware meandering + Chaikin smoothing.
#[allow(clippy::too_many_arguments)]
fn extract_vector_rivers(
    planet: &PhysicalPlanet,
    flow_dir: &[u32],
    flux: &[f32],
    is_lake: &[bool],
    lake_shore_sdf: &[f32],
    sea_level: f32,
    trunk_threshold: f32,
    seed: u64,
) -> Vec<RiverPolyline> {
    let n = planet.positions.len();
    let is_dry = |i: usize| -> bool { planet.elevation[i] > sea_level && !is_lake[i] };

    // 1. Compute each dry-land cell's basin outlet discharge (`basin_outlet_flux[i]`) and longest
    //    upstream path length (`basin_max_hops[i]`) along the acyclic flow tree so we can filter
    //    out tiny 2–3 cell coastal rills while retaining real continental watersheds.
    let mut basin_outlet_flux = vec![-1.0_f32; n];
    let mut basin_mouth_cell = vec![NO_NEIGHBOR; n];
    let mut path_buf: Vec<usize> = Vec::with_capacity(64);
    for start in 0..n {
        if !is_dry(start) || basin_outlet_flux[start] >= 0.0 {
            continue;
        }
        path_buf.clear();
        let mut curr = start;
        let (outlet_flux, mouth_idx) = loop {
            if basin_outlet_flux[curr] >= 0.0 {
                break (basin_outlet_flux[curr], basin_mouth_cell[curr]);
            }
            path_buf.push(curr);
            let down = flow_dir[curr];
            if down == NO_NEIGHBOR || !is_dry(down as usize) || path_buf.len() >= 1024 {
                break (flux[curr], curr as u32);
            }
            curr = down as usize;
        };
        for &c in &path_buf {
            basin_outlet_flux[c] = outlet_flux;
            basin_mouth_cell[c] = mouth_idx;
        }
    }

    // Compute longest dry-land upstream chain feeding each basin mouth (Kahn topological pass).
    let mut dry_in_deg = vec![0u16; n];
    for i in 0..n {
        if is_dry(i) {
            let down = flow_dir[i];
            if down != NO_NEIGHBOR && is_dry(down as usize) {
                dry_in_deg[down as usize] = dry_in_deg[down as usize].saturating_add(1);
            }
        }
    }
    let mut max_upstream_hops = vec![0u16; n];
    let mut hop_queue: Vec<usize> = (0..n)
        .filter(|&i| is_dry(i) && dry_in_deg[i] == 0)
        .collect();
    let mut h_head = 0usize;
    while h_head < hop_queue.len() {
        let u = hop_queue[h_head];
        h_head += 1;
        let hops = max_upstream_hops[u].max(1);
        max_upstream_hops[u] = hops;
        let down = flow_dir[u];
        if down != NO_NEIGHBOR {
            let d = down as usize;
            if is_dry(d) {
                max_upstream_hops[d] = max_upstream_hops[d].max(hops.saturating_add(1));
                dry_in_deg[d] = dry_in_deg[d].saturating_sub(1);
                if dry_in_deg[d] == 0 {
                    hop_queue.push(d);
                }
            }
        }
    }

    // 2. Record any highland lake cell that drains directly out into a dry-land outlet cell so
    //    lake-fed rivers originate seamlessly at the exact `lake_shore_sdf == 0.0` shoreline!
    let mut upstream_lake_cell: Vec<Option<usize>> = vec![None; n];
    for u in 0..n {
        if is_lake[u] && lake_shore_sdf[u] > 0.0 {
            let down = flow_dir[u];
            if down != NO_NEIGHBOR {
                let d = down as usize;
                if is_dry(d) {
                    let replace = match upstream_lake_cell[d] {
                        None => true,
                        Some(prev) => flux[u] > flux[prev],
                    };
                    if replace {
                        upstream_lake_cell[d] = Some(u);
                    }
                }
            }
        }
    }

    // 3. Two-tier watershed selection:
    //    Require standalone basins to have substantial trunk discharge AND either a real inland
    //    watershed length (`>= min_basin_hops`) or major discharge (`>= 2.2 * trunk_threshold`,
    //    e.g. a lake-fed outlet), eliminating parallel coastal rills.
    //    Level 7 edges are half as long as Level 6, so `10` hops == `5` L6 hops physically!
    let linear_scale: u16 = 1u16 << (planet.level.saturating_sub(6).min(3) as u16);
    let min_basin_hops: u16 = 5 * linear_scale;
    let tributary_threshold = (trunk_threshold * 0.25).max(800.0);
    let mut in_network = vec![false; n];
    for i in 0..n {
        if !is_dry(i) || flux[i] < tributary_threshold {
            continue;
        }
        let mouth = basin_mouth_cell[i];
        if mouth == NO_NEIGHBOR {
            continue;
        }
        let outlet_flux = basin_outlet_flux[i];
        let basin_hops = max_upstream_hops[mouth as usize];
        let qualifies_basin = outlet_flux >= trunk_threshold
            && (basin_hops >= min_basin_hops || outlet_flux >= trunk_threshold * 2.2);
        if qualifies_basin {
            in_network[i] = true;
        }
    }

    // 3b. Trace every river & tributary headwater UPSTREAM into mountains and highlands!
    //     High alpine slopes have small catchment area (< tributary_threshold), which previously
    //     chopped off rivers at the foothills so they looked like they started randomly on plains.
    //     Walking each non-lake headwater upstream along its steepest highland feeder connects
    //     every continental river cleanly to its real mountain/ridge source!
    let mut upstream_dry: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 0..n {
        if is_dry(u) {
            let down = flow_dir[u];
            if down != NO_NEIGHBOR {
                let d = down as usize;
                if is_dry(d) {
                    upstream_dry[d].push(u);
                }
            }
        }
    }

    let initial_headwaters: Vec<usize> = (0..n)
        .filter(|&i| {
            in_network[i]
                && upstream_lake_cell[i].is_none()
                && !upstream_dry[i].iter().any(|&u| in_network[u])
        })
        .collect();
    let max_climb_hops = (5 * linear_scale as usize).min(24);
    for head in initial_headwaters {
        let mut curr = head;
        for _step in 0..max_climb_hops {
            let z_curr = planet.elevation[curr];
            // Pick the highest-elevation / strongest-runoff upstream feeder climbing into highlands.
            let mut best_up: Option<usize> = None;
            let mut best_score = 0.0_f32;
            for &u in &upstream_dry[curr] {
                if in_network[u] {
                    continue;
                }
                let z_u = planet.elevation[u];
                let climb = z_u - z_curr;
                // Climb uphill into highlands/mountains (`z_u >= 420 m`) or strong upper valleys.
                let is_highland_source = climb > 25.0 && (z_u >= 420.0 || flux[u] >= tributary_threshold * 0.45);
                if is_highland_source {
                    let score = (z_u - sea_level).max(0.0) * 1.4 + flux[u] * 0.65;
                    if score > best_score {
                        best_score = score;
                        best_up = Some(u);
                    }
                }
            }
            if let Some(u) = best_up {
                in_network[u] = true;
                curr = u;
            } else {
                break;
            }
        }
    }

    // 4. Compute incoming tributary count (`river_in_degree`), prune isolated 1-cell coastal
    //    stubs, and enforce natural binary Y-junctions (`in_degree <= 2`) so opposite left/right
    //    tributaries never collide at the exact same vertex as unnatural 4-way `+` crossroads!
    let mut river_in_degree = vec![0u8; n];
    for i in 0..n {
        if in_network[i] {
            let down = flow_dir[i];
            if down != NO_NEIGHBOR && in_network[down as usize] {
                river_in_degree[down as usize] = river_in_degree[down as usize].saturating_add(1);
            }
        }
    }
    for i in 0..n {
        if in_network[i] && river_in_degree[i] == 0 && upstream_lake_cell[i].is_none() {
            let down = flow_dir[i];
            if down == NO_NEIGHBOR || !is_dry(down as usize) {
                in_network[i] = false;
            }
        }
    }

    // Eliminate `+`-shaped 3+/4-way confluences: keep the top 2 strongest incoming branches
    // (mainstem + primary tributary) at every vertex and prune weaker excess opposite-side twigs
    // upstream so left/right tributaries always stagger cleanly as natural Y-junctions.
    let mut in_feeders: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        if in_network[i] {
            let down = flow_dir[i];
            if down != NO_NEIGHBOR && in_network[down as usize] {
                in_feeders[down as usize].push(i);
            }
        }
    }
    let mut prune_stack: Vec<usize> = Vec::new();
    for d in 0..n {
        if in_feeders[d].len() >= 3 {
            let mut ranked = in_feeders[d].clone();
            ranked.sort_by(|&a, &b| flux[b].total_cmp(&flux[a]).then_with(|| a.cmp(&b)));
            // Keep top 2 (mainstem + largest tributary); prune excess opposite-side tributaries.
            for &drop_root in &ranked[2..] {
                prune_stack.push(drop_root);
            }
        }
    }
    while let Some(u) = prune_stack.pop() {
        if !in_network[u] {
            continue;
        }
        in_network[u] = false;
        for &up in &in_feeders[u] {
            if in_network[up] {
                prune_stack.push(up);
            }
        }
    }

    // Recompute clean `river_in_degree` (now strictly <= 2 everywhere -> pure Y-junctions!).
    river_in_degree.fill(0);
    for i in 0..n {
        if in_network[i] {
            let down = flow_dir[i];
            if down != NO_NEIGHBOR && in_network[down as usize] {
                river_in_degree[down as usize] = river_in_degree[down as usize].saturating_add(1);
            }
        }
    }

    // 4b. Precompute shared off-grid organic anchor positions for strictly inland river vertices
    //     so even confluences and bends break completely free of the 60° hex-lattice points while
    //     keeping every confluence pinned to a SINGLE identical 3D point across all branches!
    //     Coastal & lake-adjacent cells stay on exact mesh positions for pixel-accurate shorelines.
    let mut anchor_pos = planet.positions.clone();
    for i in 0..n {
        if !in_network[i] {
            continue;
        }
        let mut touches_water = false;
        let mut min_dist = f32::MAX;
        for &nbr in &planet.neighbors[i] {
            if nbr == NO_NEIGHBOR {
                continue;
            }
            let ni = nbr as usize;
            if !is_dry(ni) {
                touches_water = true;
                break;
            }
            min_dist = min_dist.min(planet.positions[i].distance(planet.positions[ni]));
        }
        if !touches_water && min_dist < f32::MAX {
            let p = planet.positions[i];
            let ref_up = if p.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let east = ref_up.cross(p).normalize_or_zero();
            let north = p.cross(east).normalize_or_zero();
            let jx = hash_signed(seed ^ (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let jy = hash_signed(seed ^ (i as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
            let mut offset = east * jx + north * jy;
            let mag = offset.length();
            if mag > 1.0 {
                offset /= mag;
            }
            anchor_pos[i] = (p + offset * (min_dist * 0.25)).normalize();
        }
    }

    // 5. Compute classic Strahler stream order via topological Kahn pass (upstream -> downstream):
    //    headwaters = 1; when 2+ tributaries of max order `m` join, downstream becomes `m + 1`.
    let mut remaining_in = river_in_degree.clone();
    let mut max_in_order = vec![0u8; n];
    let mut max_in_count = vec![0u8; n];
    let mut strahler_order = vec![1u8; n];
    let mut queue: Vec<usize> = (0..n)
        .filter(|&i| in_network[i] && remaining_in[i] == 0)
        .collect();
    let mut q_head = 0usize;
    while q_head < queue.len() {
        let u = queue[q_head];
        q_head += 1;
        let ord = if max_in_order[u] == 0 {
            1
        } else if max_in_count[u] >= 2 {
            max_in_order[u].saturating_add(1)
        } else {
            max_in_order[u]
        };
        strahler_order[u] = ord;

        let down = flow_dir[u];
        if down != NO_NEIGHBOR {
            let d = down as usize;
            if in_network[d] {
                if ord > max_in_order[d] {
                    max_in_order[d] = ord;
                    max_in_count[d] = 1;
                } else if ord == max_in_order[d] {
                    max_in_count[d] = max_in_count[d].saturating_add(1);
                }
                remaining_in[d] = remaining_in[d].saturating_sub(1);
                if remaining_in[d] == 0 {
                    queue.push(d);
                }
            }
        }
    }

    // 6. Trace every non-overlapping branch from Headwater (`in_deg == 0`) or Confluence
    //    (`in_deg >= 2`) downstream to the next Confluence or exact Shoreline Mouth.
    let mut rivers = Vec::new();
    for start in 0..n {
        if !in_network[start] {
            continue;
        }
        let is_headwater = river_in_degree[start] == 0;
        let is_confluence = river_in_degree[start] >= 2;
        if !is_headwater && !is_confluence {
            continue;
        }

        let mut raw_points: Vec<(Vec3, f32, f32)> = Vec::with_capacity(24);
        let mut pin_start_straight = false;
        let mut pin_end_straight = false;
        let mut ends_at_confluence = false;

        // Headwater start: either exit cleanly from an upstream lake shoreline or taper to a spring.
        if is_headwater {
            if let Some(lake_u) = upstream_lake_cell[start] {
                let s_lake = lake_shore_sdf[lake_u];
                let s_land = lake_shore_sdf[start];
                let t = (s_lake / (s_lake - s_land).max(1e-3)).clamp(0.05, 0.95);
                let outlet_pos = planet.positions[lake_u]
                    .lerp(planet.positions[start], t)
                    .normalize();
                raw_points.push((outlet_pos, flux[start], planet.elevation[start]));
                pin_start_straight = true;
            }
            let start_flux = if pin_start_straight {
                flux[start]
            } else {
                // Gently taper headwater spring tips to ~55% of first cell discharge.
                (flux[start] * 0.55).max(tributary_threshold * 0.35)
            };
            raw_points.push((anchor_pos[start], start_flux, planet.elevation[start]));
        } else {
            // Confluence start: strictly pinned to shared confluence anchor with full discharge.
            raw_points.push((anchor_pos[start], flux[start], planet.elevation[start]));
        }

        let mut curr = start;
        let mut steps = 0usize;
        let mut branch_order = strahler_order[start];

        while steps < 512 {
            let down = flow_dir[curr];
            if down == NO_NEIGHBOR {
                break;
            }
            let next = down as usize;

            // Case A: Entering ocean, inland sea, or highland lake — interpolate onto the exact
            // visual shoreline contour (`elev == sea_level` for below-sea-level water, or
            // `lake_shore_sdf == 0.0` for above-sea-level highland lakes).
            if planet.elevation[next] <= sea_level || is_lake[next] {
                let t = if planet.elevation[next] <= sea_level {
                    let denom = (planet.elevation[curr] - planet.elevation[next]).max(1e-3);
                    ((planet.elevation[curr] - sea_level) / denom).clamp(0.0, 1.0)
                } else if lake_shore_sdf[next] > 0.0 {
                    let s_curr = lake_shore_sdf[curr];
                    let s_next = lake_shore_sdf[next];
                    ((-s_curr) / (s_next - s_curr).max(1e-3)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let mouth_pos = planet.positions[curr]
                    .lerp(planet.positions[next], t)
                    .normalize();
                let mouth_elev = planet.elevation[curr] + (planet.elevation[next] - planet.elevation[curr]) * t;
                raw_points.push((mouth_pos, flux[curr], mouth_elev.max(sea_level)));
                pin_end_straight = true;
                break;
            }

            // Case B: Arriving at a downstream confluence — pin exact shared anchor with THIS
            // tributary's own arriving discharge `flux[curr]` so slender tributaries don't flare!
            if river_in_degree[next] >= 2 {
                raw_points.push((anchor_pos[next], flux[curr], planet.elevation[next]));
                ends_at_confluence = true;
                break;
            }

            if !in_network[next] {
                break;
            }

            branch_order = branch_order.max(strahler_order[next]);
            raw_points.push((anchor_pos[next], flux[next], planet.elevation[next]));
            curr = next;
            steps += 1;
        }

        if raw_points.len() < 2 {
            continue;
        }

        let meander_octaves = match planet.level {
            0..=6 => 3usize,
            7 => 2usize,
            _ => 1usize,
        };
        let meandered = refine_river_meandering(
            &raw_points,
            seed ^ (start as u64 * 0x9E37_79B9),
            pin_start_straight,
            pin_end_straight,
            is_confluence,
            ends_at_confluence,
            meander_octaves,
        );
        if meandered.len() >= 2 {
            let max_flux = meandered
                .iter()
                .map(|p| p.flux)
                .fold(0.0_f32, f32::max);
            rivers.push(RiverPolyline {
                points: meandered,
                max_flux,
                stream_order: branch_order,
            });
        }
    }

    // Sort highest-discharge mainstems first for deterministic ordering & clean rendering.
    rivers.sort_by(|a, b| {
        b.max_flux
            .total_cmp(&a.max_flux)
            .then_with(|| b.stream_order.cmp(&a.stream_order))
    });
    rivers
}

/// Refines a river polyline with **3-octave recursive fractal midpoint displacement** followed
/// by a light corner-rounding pass. Unlike single-midpoint + heavy Chaikin (which produced stiff
/// parabolic bows), multi-scale displacement creates natural coarse valley turns, medium bends,
/// and fine organic river wiggles while keeping endpoints strictly pinned and shoreline approaches
/// clean so rivers never dip into ocean/lakes.
fn refine_river_meandering(
    raw: &[(Vec3, f32, f32)],
    branch_seed: u64,
    pin_start_straight: bool,
    pin_end_straight: bool,
    starts_at_confluence: bool,
    ends_at_confluence: bool,
    octaves: usize,
) -> Vec<RiverPoint> {
    if raw.len() < 2 {
        return Vec::new();
    }

    // Track `(pos, flux, local_sinuosity, shore_lock_flag)` across fractal subdivision octaves.
    let mut pts: Vec<(Vec3, f32, f32, bool)> = Vec::with_capacity(raw.len() * (1 << octaves.min(3)));
    let last_idx = raw.len() - 1;
    for (i, &(p, f, z)) in raw.iter().enumerate() {
        let drop_m = if i < last_idx {
            (z - raw[i + 1].2).abs()
        } else {
            (raw[i - 1].2 - z).abs()
        };
        // Even upland streams bend organically (0.55 floor); flat plains meander richly (1.0).
        let sinuosity = 0.55 + 0.45 / (1.0 + drop_m / 480.0);
        let locked_shore = (i == 0 && pin_start_straight) || (i == last_idx && pin_end_straight);
        pts.push((p, f, sinuosity, locked_shore));
    }

    let phase_parity = (branch_seed & 1) as usize;
    // Multi-scale fractal octaves: coarse valley turns, medium bends, fine organic kinks.
    // Level 6 runs 3 octaves (~100 km / 8 = 12.5 km); Level 7 runs 2 octaves (~50 km / 4 = 12.5 km).
    let octave_amps: [(f32, u64, bool); 3] = [
        (0.28, 0x9E37_79B9_7F4A_7C15, true),
        (0.25, 0xBF58_476D_1CE4_E5B9, false),
        (0.21, 0x94D0_49BB_1331_11EB, false),
    ];

    for (oct, &(base_amp, oct_salt, alternate_sign)) in octave_amps
        .iter()
        .take(octaves.clamp(1, 3))
        .enumerate()
    {
        let mut next_pts: Vec<(Vec3, f32, f32, bool)> = Vec::with_capacity(pts.len() * 2);
        let seg_count = pts.len() - 1;
        for i in 0..seg_count {
            let (p0, f0, s0, lock0) = pts[i];
            let (p1, f1, s1, lock1) = pts[i + 1];
            next_pts.push((p0, f0, s0, lock0));

            let seg_vec = p1 - p0;
            let seg_len = seg_vec.length();
            if seg_len > 1e-5 {
                let mid = (p0 + p1).normalize();
                let tangent = seg_vec / seg_len;
                let perp = mid.cross(tangent).normalize_or_zero();
                let sinu = 0.5 * (s0 + s1);
                let is_shore_seg = (i == 0 && lock0) || (i + 1 == seg_count && lock1);

                let mut amp = if is_shore_seg { 0.0 } else { base_amp };
                if !is_shore_seg
                    && ((i == 0 && starts_at_confluence) || (i + 1 == seg_count && ends_at_confluence))
                {
                    amp *= 0.45;
                }

                let h = hash_signed(
                    branch_seed
                        ^ oct_salt
                        ^ ((oct as u64 + 1).wrapping_mul(0x517C_C1B7))
                        ^ ((i as u64).wrapping_mul(7919)),
                );
                let signed_val = if alternate_sign {
                    let sgn = if (i + phase_parity) % 2 == 0 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    sgn * (0.45 + 0.55 * h.abs())
                } else {
                    h
                };

                let displaced = (mid + perp * (signed_val * seg_len * amp * sinu)).normalize();
                next_pts.push((displaced, 0.5 * (f0 + f1), sinu, false));
            }
        }
        next_pts.push(*pts.last().unwrap());
        pts = next_pts;
    }

    // Light single-pass corner relaxation (`0.18 / 0.64 / 0.18`, endpoints strictly pinned)
    // softens sharp spikes while keeping all multi-scale organic river bends lively!
    let mut smooth: Vec<(Vec3, f32)> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        if i == 0 || i + 1 == pts.len() {
            smooth.push((pts[i].0, pts[i].1));
        } else {
            let p = (pts[i - 1].0 * 0.18 + pts[i].0 * 0.64 + pts[i + 1].0 * 0.18).normalize();
            let f = pts[i - 1].1 * 0.18 + pts[i].1 * 0.64 + pts[i + 1].1 * 0.18;
            smooth.push((p, f));
        }
    }

    // Convert to RiverPoints with precomputed `(lat_rad, lon_rad)`.
    let mut out = Vec::with_capacity(smooth.len());
    for (pos, f) in smooth {
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        out.push(RiverPoint {
            pos,
            lat_rad,
            lon_rad,
            flux: f,
        });
    }
    out
}

/// Checks if a segment between two `RiverPoint`s crosses the antimeridian (`|Δlon| > PI`).
#[inline]
pub fn river_segment_crosses_antimeridian(a: RiverPoint, b: RiverPoint) -> bool {
    (a.lon_rad - b.lon_rad).abs() > PI * 0.9
}

/// Checks if a segment between two `RiverPoint`s crosses the flat-map seam at `central_meridian_rad ± PI`.
#[inline]
pub fn river_segment_crosses_seam(a: RiverPoint, b: RiverPoint, central_meridian_rad: f32) -> bool {
    let la = crate::projection::wrap_longitude(a.lon_rad - central_meridian_rad);
    let lb = crate::projection::wrap_longitude(b.lon_rad - central_meridian_rad);
    (la - lb).abs() > PI * 0.9
}

/// Preserves an existing river network (e.g., from Level 6) when subdividing to Level 7,
/// trimming any mouths/outlets that fell underwater after Loop-subdivision coastline shifts
/// and gently extending any mouths that now sit slightly inland of the new Level-7 shoreline.
pub fn adjust_rivers_for_subdivided_surface(
    prev_rivers: &[RiverPolyline],
    planet: &PhysicalPlanet,
    flow_dir: &[u32],
    is_lake: &[bool],
    lake_shore_sdf: &[f32],
    sea_level: f32,
) -> Vec<RiverPolyline> {
    let n = planet.positions.len();
    if prev_rivers.is_empty() || n == 0 {
        return Vec::new();
    }

    // Build vertex -> incident triangles lookup for exact barycentric sampling on the new surface.
    let mut vertex_tris: Vec<Vec<u32>> = vec![Vec::with_capacity(6); n];
    for (ti, &[a, b, c]) in planet.triangles.iter().enumerate() {
        let t = ti as u32;
        vertex_tris[a as usize].push(t);
        vertex_tris[b as usize].push(t);
        vertex_tris[c as usize].push(t);
    }

    let sample_elev_lake = |p: Vec3| -> (f32, f32) {
        let best = planet.nearest_vertex(p) as usize;
        for &ti in &vertex_tris[best] {
            let [a, b, c] = planet.triangles[ti as usize];
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let pa = planet.positions[ia];
            let pb = planet.positions[ib];
            let pc = planet.positions[ic];
            let w0 = p.dot(pb.cross(pc));
            let w1 = p.dot(pc.cross(pa));
            let w2 = p.dot(pa.cross(pb));
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                let sum = (w0 + w1 + w2).max(1e-8);
                let u0 = w0.max(0.0) / sum;
                let u1 = w1.max(0.0) / sum;
                let u2 = w2.max(0.0) / sum;
                let elev =
                    planet.elevation[ia] * u0 + planet.elevation[ib] * u1 + planet.elevation[ic] * u2;
                let lsdf = lake_shore_sdf[ia] * u0
                    + lake_shore_sdf[ib] * u1
                    + lake_shore_sdf[ic] * u2;
                return (elev, lsdf);
            }
        }
        (planet.elevation[best], lake_shore_sdf[best])
    };

    let is_water_at = |p: Vec3| -> bool {
        let (elev, lsdf) = sample_elev_lake(p);
        elev <= sea_level || lsdf > 0.0
    };

    // Binary-search the exact shoreline crossing between a dry point and a wet point (`6` steps).
    let bisect_shore = |dry: RiverPoint, wet: RiverPoint| -> RiverPoint {
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        for _ in 0..7 {
            let mid = 0.5 * (lo + hi);
            let p = dry.pos.lerp(wet.pos, mid).normalize();
            if is_water_at(p) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let t = 0.5 * (lo + hi);
        let pos = dry.pos.lerp(wet.pos, t).normalize();
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        RiverPoint {
            pos,
            lat_rad,
            lon_rad,
            flux: dry.flux + (wet.flux - dry.flux) * t,
        }
    };

    // Collect start positions of all branches so we can distinguish confluences from river mouths!
    let branch_starts: Vec<Vec3> = prev_rivers
        .iter()
        .filter_map(|r| r.points.first().map(|pt| pt.pos))
        .collect();

    let mut adjusted = Vec::with_capacity(prev_rivers.len());

    for river in prev_rivers {
        if river.points.len() < 2 {
            continue;
        }
        let orig_end = *river.points.last().unwrap();
        let ends_at_confluence = branch_starts
            .iter()
            .any(|&s| s.distance(orig_end.pos) < 1e-4);

        // 1. Trim any leading points that got submerged by a shifted Level-7 lake/bay shoreline.
        let mut first_dry = 0usize;
        while first_dry < river.points.len() && is_water_at(river.points[first_dry].pos) {
            first_dry += 1;
        }
        if first_dry >= river.points.len() {
            continue;
        }

        let mut pts: Vec<RiverPoint> = Vec::with_capacity(river.points.len() + 6);
        if first_dry > 0 {
            let shore_start = bisect_shore(river.points[first_dry], river.points[first_dry - 1]);
            pts.push(shore_start);
        }
        pts.push(river.points[first_dry]);

        // 2. Walk downstream and clip cleanly if the new Level-7 coastline/lake shifted inland.
        let mut hit_water = false;
        for i in (first_dry + 1)..river.points.len() {
            let prev = river.points[i - 1];
            let curr = river.points[i];
            if is_water_at(curr.pos) {
                let shore_mouth = bisect_shore(prev, curr);
                pts.push(shore_mouth);
                hit_water = true;
                break;
            }
            pts.push(curr);
        }

        // 3. If this branch originally ended at a shoreline mouth (NOT a confluence) and the
        //    new Level-7 coastline shifted slightly outward, extend smoothly downhill to the shore!
        if !ends_at_confluence && !hit_water {
            let last_pt = *pts.last().unwrap();
            let mut v = planet.nearest_vertex(last_pt.pos) as usize;
            let mut ext_pts: Vec<RiverPoint> = Vec::new();
            let mut reached_water = false;

            for _hop in 0..6 {
                let down = flow_dir[v];
                if down == NO_NEIGHBOR {
                    break;
                }
                let next = down as usize;
                let next_pos = planet.positions[next];
                let (lat_rad, lon_rad) = vec3_to_lat_lon(next_pos);
                let next_rp = RiverPoint {
                    pos: next_pos,
                    lat_rad,
                    lon_rad,
                    flux: last_pt.flux,
                };
                if planet.elevation[next] <= sea_level || is_lake[next] {
                    let prev_dry = ext_pts.last().copied().unwrap_or(last_pt);
                    ext_pts.push(bisect_shore(prev_dry, next_rp));
                    reached_water = true;
                    break;
                }
                ext_pts.push(next_rp);
                v = next;
            }

            if reached_water {
                pts.extend(ext_pts);
            }
        }

        if pts.len() >= 2 {
            adjusted.push(RiverPolyline {
                points: pts,
                max_flux: river.max_flux,
                stream_order: river.stream_order,
            });
        }
    }

    adjusted
}

#[inline]
fn hash_signed(mut x: u64) -> f32 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::climate::{ClimateConfig, simulate_climate};
    use crate::world::World;

    #[test]
    fn priority_flood_eliminates_pits_and_flow_graph_is_acyclic() {
        let mut world = World::with_level(2026_0505, 4);
        let cfg = HydrologyConfig::default();
        let deltas = run_hydrology_pass_1(&mut world.physical, &world.overrides.locked_cells, cfg);
        simulate_climate(&mut world.physical, ClimateConfig::default());
        let hydro = run_hydrology_pass_2(
            &mut world.physical,
            &world.overrides.locked_cells,
            world.seed,
            cfg,
            deltas,
        );

        let n = world.physical.positions.len();
        assert_eq!(world.physical.flow_dir.len(), n);
        assert_eq!(world.physical.flux.len(), n);
        assert_eq!(hydro.is_lake.len(), n);

        // Verify zero cycles in the drainage tree!
        for start in 0..n {
            let mut curr = start;
            let mut hops = 0usize;
            while world.physical.flow_dir[curr] != NO_NEIGHBOR {
                curr = world.physical.flow_dir[curr] as usize;
                hops += 1;
                assert!(hops < n, "Cycle detected in flow_dir starting at {start}");
            }
        }
    }

    #[test]
    fn locked_cells_are_protected_from_hydrology_erosion() {
        let mut world = World::with_level(2026_0606, 4);
        // Lock every continental cell and verify Pass 1 + Pass 2 erosion never alters them.
        for i in 0..world.physical.positions.len() {
            if world.physical.elevation[i] > 0.0 {
                world.overrides.locked_cells[i] = true;
            }
        }
        let before = world.physical.elevation.clone();
        let cfg = HydrologyConfig {
            erosion_strength: 1.0,
            ..Default::default()
        };
        let deltas = run_hydrology_pass_1(&mut world.physical, &world.overrides.locked_cells, cfg);
        simulate_climate(&mut world.physical, ClimateConfig::default());
        let _ = run_hydrology_pass_2(
            &mut world.physical,
            &world.overrides.locked_cells,
            world.seed,
            cfg,
            deltas,
        );

        for i in 0..before.len() {
            if world.overrides.locked_cells[i] {
                assert_eq!(
                    world.physical.elevation[i], before[i],
                    "Locked cell {i} was unexpectedly eroded"
                );
            }
        }
    }

    #[test]
    fn river_networks_have_branching_tributaries_and_stop_at_shoreline() {
        // Level 6 matches real app resolution so watershed sizes match production behavior.
        let world = World::new(2026_0101);
        let rivers = &world.hydrology.rivers;
        assert!(
            !rivers.is_empty(),
            "Expected rivers to be extracted on default Level-6 planet"
        );

        let max_order = rivers.iter().map(|r| r.stream_order).max().unwrap_or(0);
        assert!(
            max_order >= 2,
            "Expected multi-order branching tributaries (Strahler order >= 2), got max_order={max_order}"
        );

        // Verify pinned confluences: at least some order-1 tributaries terminate cleanly at the
        // exact start vertex of an order-2+ downstream branch.
        let mainstem_starts: Vec<Vec3> = rivers
            .iter()
            .filter(|r| r.stream_order >= 2)
            .map(|r| r.points[0].pos)
            .collect();
        let pinned_tributaries = rivers
            .iter()
            .filter(|r| r.stream_order == 1)
            .filter(|r| {
                let end_pos = r.points.last().unwrap().pos;
                mainstem_starts.iter().any(|&s| s.distance(end_pos) < 1e-4)
            })
            .count();
        assert!(
            pinned_tributaries >= 10,
            "Expected many tributaries pinned cleanly to mainstem confluences, got {pinned_tributaries}"
        );

        // Verify zero river endpoints overshoot onto deep ocean vertex centers.
        let mut deep_ocean_overshoots = 0usize;
        for r in rivers {
            let end_pos = r.points.last().unwrap().pos;
            let nearest = world.physical.nearest_vertex(end_pos) as usize;
            let dist_to_vertex = world.physical.positions[nearest].distance(end_pos);
            if world.physical.elevation[nearest] < -200.0 && dist_to_vertex < 1e-4 {
                deep_ocean_overshoots += 1;
            }
        }
        assert_eq!(
            deep_ocean_overshoots, 0,
            "River endpoints must terminate on the shoreline contour, not at deep ocean vertex centers"
        );

        // Verify zero standalone 1-cell geometric hexagon lakes exist.
        let mut lone_hex_lakes = 0usize;
        for (i, &is_l) in world.hydrology.is_lake.iter().enumerate() {
            if is_l {
                let has_nbr_lake = world.physical.neighbors[i]
                    .iter()
                    .any(|&nbr| nbr != NO_NEIGHBOR && world.hydrology.is_lake[nbr as usize]);
                if !has_nbr_lake {
                    lone_hex_lakes += 1;
                }
            }
        }
        assert_eq!(
            lone_hex_lakes, 0,
            "Isolated 1-cell lakes render as geometric hexagons and should be pruned"
        );
    }
}
