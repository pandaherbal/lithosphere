//! Deterministic physical feature extraction and cartographic naming for Oceans, Continents,
//! Inland Seas/Lakes, and Major Rivers (ARCHITECTURE.md §6.3, Phase 5).
//!
//! Uses interior BFS "pole of inaccessibility" placement so every continent, ocean, and lake
//! label sits cleanly inside the widest visual heart of its feature rather than floating off
//! a C-shaped coast into water.

use crate::hydrology::HydrologyData;
use crate::sphere::{NO_NEIGHBOR, vec3_to_lat_lon};
use crate::tectonics::{Volcano, VolcanoKind};
use crate::world::PhysicalPlanet;
use glam::Vec3;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

/// Cartographic label categories (Country & City categories activate in Phase 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LabelCategory {
    Ocean,
    Continent,
    SeaOrLake,
    River,
    Volcano,
    MountainRange,
    DesertOrPlateau,
    BayOrStrait,
    IslandOrPeninsula,
    Country,
    City,
}

impl LabelCategory {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ocean => "Oceans",
            Self::Continent => "Continents",
            Self::SeaOrLake => "Seas & Lakes",
            Self::River => "Rivers",
            Self::Volcano => "Volcanoes",
            Self::MountainRange => "Mountain Ranges",
            Self::DesertOrPlateau => "Deserts & Plateaus",
            Self::BayOrStrait => "Bays & Straits",
            Self::IslandOrPeninsula => "Islands & Peninsulas",
            Self::Country => "Countries",
            Self::City => "Cities",
        }
    }
}

/// A deterministic, collision-prioritized geographic map label anchored on the unit sphere.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapLabel {
    pub text: String,
    pub category: LabelCategory,
    /// Unit-sphere anchor position (pole of inaccessibility for area features, midpoint for rivers).
    pub pos: Vec3,
    pub lat_rad: f32,
    pub lon_rad: f32,
    /// Higher-priority features (larger oceans, continents, major trunks) win collision culling.
    pub priority: f32,
    /// Minimum camera zoom at which this label fades in smoothly.
    pub min_zoom: f32,
}

/// Extracts deterministic Oceans, Continents, Seas/Lakes, and Major Rivers from the current
/// physical planet and hydrology state.
pub fn extract_physical_labels(
    planet: &PhysicalPlanet,
    hydrology: &HydrologyData,
    volcanoes: &[Volcano],
    sea_level: f32,
    seed: u64,
) -> Vec<MapLabel> {
    let n = planet.positions.len();
    if n == 0 {
        return Vec::new();
    }

    let level_area_scale = 4.0_f32.powi((planet.level as i32 - 6).max(0));
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4C41_4245_4C53_0005);
    let mut used_names: HashSet<String> = HashSet::new();
    let mut labels = Vec::new();

    // ------------------------------------------------------------------------
    // 1. Continents & Major Islands (connected dry land components)
    // ------------------------------------------------------------------------
    let is_dry_land = |i: usize| -> bool {
        planet.elevation[i] > sea_level && !hydrology.is_lake.get(i).copied().unwrap_or(false)
    };
    let land_components = connected_components(n, &planet.neighbors, is_dry_land);

    let min_continent_cells = (42.0 * level_area_scale) as usize;
    let min_island_cells = (14.0 * level_area_scale) as usize;

    // Sort largest-first for deterministic naming priority.
    let mut sorted_land = land_components;
    sorted_land.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let mut continent_count = 0usize;
    for comp in &sorted_land {
        if comp.len() < min_island_cells || continent_count >= 18 {
            break;
        }
        let anchor_idx = pole_of_inaccessibility(comp, planet, is_dry_land);
        let pos = planet.positions[anchor_idx];
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let is_major = comp.len() >= min_continent_cells;

        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Continent);
        let text = if is_major {
            base.to_uppercase()
        } else {
            format!("{base} Isle")
        };

        let area_norm = comp.len() as f32 / level_area_scale;
        let min_zoom = if area_norm >= 420.0 {
            0.50
        } else if area_norm >= 110.0 {
            0.85
        } else if is_major {
            1.35
        } else {
            2.45
        };

        labels.push(MapLabel {
            text,
            category: LabelCategory::Continent,
            pos,
            lat_rad,
            lon_rad,
            priority: 1000.0 + area_norm,
            min_zoom,
        });
        continent_count += 1;
    }

    // ------------------------------------------------------------------------
    // 2. Oceans & Major Ocean Basins
    // ------------------------------------------------------------------------
    let is_ocean = |i: usize| -> bool {
        planet.elevation[i] <= sea_level && !hydrology.is_lake.get(i).copied().unwrap_or(false)
    };
    let ocean_components = connected_components(n, &planet.neighbors, is_ocean);
    let mut sorted_oceans = ocean_components;
    sorted_oceans.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let min_ocean_basin_cells = (160.0 * level_area_scale) as usize;
    let mut ocean_anchors: Vec<Vec3> = Vec::new();
    for comp in &sorted_oceans {
        if comp.len() < min_ocean_basin_cells {
            break;
        }
        // Global oceans often form one huge connected body: place up to 5 well-spaced ocean
        // basin labels at the deepest interior points (minimum 52° angular separation!).
        let target_basins = ((comp.len() as f32 / (2200.0 * level_area_scale)).round() as usize)
            .clamp(1, 5);
        let dist_map = interior_bfs_distances(comp, planet, is_ocean);

        let mut candidates: Vec<(usize, u16)> = comp
            .iter()
            .map(|&idx| (idx, dist_map[idx]))
            .collect();
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut placed = 0usize;
        let min_sep_cos = 50.0_f32.to_radians().cos();
        for (idx, depth_hops) in candidates {
            if placed >= target_basins {
                break;
            }
            let pos = planet.positions[idx];
            // Avoid placing ocean labels right on the extreme poles where Mercator stretches.
            if pos.y.abs() > 0.90 {
                continue;
            }
            if ocean_anchors.iter().any(|&a| a.dot(pos) > min_sep_cos) {
                continue;
            }
            ocean_anchors.push(pos);
            let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
            let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Ocean);
            let text = if placed == 0 || depth_hops >= 6 {
                format!("{} OCEAN", base.to_uppercase())
            } else {
                format!("{} SEA", base.to_uppercase())
            };
            labels.push(MapLabel {
                text,
                category: LabelCategory::Ocean,
                pos,
                lat_rad,
                lon_rad,
                priority: 920.0 + (depth_hops as f32) * 18.0 - (placed as f32) * 12.0,
                min_zoom: if placed < 3 { 0.50 } else { 1.15 },
            });
            placed += 1;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Inland Seas & Major Lakes
    // ------------------------------------------------------------------------
    let is_lake = |i: usize| -> bool { hydrology.is_lake.get(i).copied().unwrap_or(false) };
    let mut lake_components = connected_components(n, &planet.neighbors, is_lake);
    lake_components.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let min_labeled_lake_cells = (3.0 * level_area_scale).round() as usize;
    for (rank, comp) in lake_components.iter().enumerate() {
        if comp.len() < min_labeled_lake_cells || rank >= 24 {
            break;
        }
        let anchor_idx = pole_of_inaccessibility(comp, planet, is_lake);
        let pos = planet.positions[anchor_idx];
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let is_below_sea = planet.elevation[anchor_idx] <= sea_level;
        // Check if any cell in this basin drains outward to dry land (freshwater outlet -> Lake!).
        let has_river_outlet = comp.iter().any(|&u| {
            let down = planet.flow_dir.get(u).copied().unwrap_or(NO_NEIGHBOR);
            down != NO_NEIGHBOR && !is_lake(down as usize) && planet.elevation[down as usize] > sea_level
        });
        let area_norm = comp.len() as f32 / level_area_scale;
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Lake);
        // Strictly reserve "<Name> Sea" for massive, closed (endorheic) Caspian-scale below-sea
        // basins (`>= 28` L6 cells, no ocean outlet). Everything else is a true Lake!
        let text = if is_below_sea && !has_river_outlet && area_norm >= 28.0 {
            format!("{base} Sea")
        } else {
            format!("Lake {base}")
        };
        labels.push(MapLabel {
            text,
            category: LabelCategory::SeaOrLake,
            pos,
            lat_rad,
            lon_rad,
            priority: 450.0 + area_norm * 4.0,
            min_zoom: if area_norm >= 12.0 { 1.85 } else { 2.85 },
        });
    }

    // ------------------------------------------------------------------------
    // 4. Major Rivers (highest-discharge mainstem branches, well-spaced)
    // ------------------------------------------------------------------------
    let mut river_anchors: Vec<Vec3> = Vec::new();
    let min_river_sep_cos = 11.0_f32.to_radians().cos();
    let mut river_count = 0usize;
    for river in &hydrology.rivers {
        if river_count >= 28 {
            break;
        }
        if river.points.len() < 4 || river.max_flux < 6_500.0 {
            continue;
        }
        // Anchor at ~55% along the mainstem branch (middle-lower reach where the river is widest).
        let mid_idx = (river.points.len() * 55 / 100).min(river.points.len() - 1);
        let pt = river.points[mid_idx];
        if river_anchors.iter().any(|&a| a.dot(pt.pos) > min_river_sep_cos) {
            continue;
        }
        river_anchors.push(pt.pos);
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::River);
        let text = format!("{base} River");
        labels.push(MapLabel {
            text,
            category: LabelCategory::River,
            pos: pt.pos,
            lat_rad: pt.lat_rad,
            lon_rad: pt.lon_rad,
            priority: 260.0 + (river.max_flux / 400.0).min(180.0),
            min_zoom: if river.max_flux >= 18_000.0 { 2.45 } else { 3.85 },
        });
        river_count += 1;
    }

    // ------------------------------------------------------------------------
    // 5. Volcanic Mountains (Stratovolcanoes, Shield Volcanoes & Calderas)
    // ------------------------------------------------------------------------
    let mut sorted_volcanoes: Vec<&Volcano> = volcanoes
        .iter()
        .filter(|v| v.peak_elevation_m > sea_level + 120.0)
        .collect();
    sorted_volcanoes.sort_by(|a, b| {
        b.peak_elevation_m
            .total_cmp(&a.peak_elevation_m)
            .then_with(|| a.pos.x.total_cmp(&b.pos.x))
    });

    for v in sorted_volcanoes.into_iter().take(28) {
        let (lat_rad, lon_rad) = vec3_to_lat_lon(v.pos);
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Volcano);
        let text = match v.kind {
            VolcanoKind::Caldera => format!("{base} Caldera"),
            VolcanoKind::Stratovolcano | VolcanoKind::ShieldVolcano => format!("Mt. {base}"),
        };
        let min_zoom = if v.peak_elevation_m >= 3800.0 {
            1.75
        } else {
            2.35
        };
        labels.push(MapLabel {
            text,
            category: LabelCategory::Volcano,
            pos: v.pos,
            lat_rad,
            lon_rad,
            priority: 340.0 + (v.peak_elevation_m / 40.0).clamp(0.0, 220.0),
            min_zoom,
        });
    }

    // ------------------------------------------------------------------------
    // 6. Mountain Ranges (connected alpine ridgelines `elev > sea + 1650 m`)
    // ------------------------------------------------------------------------
    let is_mountain = |i: usize| -> bool {
        planet.elevation[i] > sea_level + 1650.0 && !is_lake(i)
    };
    let mut mtn_comps = connected_components(n, &planet.neighbors, is_mountain);
    mtn_comps.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    let min_mtn_cells = (7.0 * level_area_scale).round() as usize;
    let mut mtn_anchors: Vec<Vec3> = Vec::new();
    let min_mtn_sep = 16.0_f32.to_radians().cos();
    for comp in &mtn_comps {
        if comp.len() < min_mtn_cells || mtn_anchors.len() >= 18 {
            break;
        }
        let anchor_idx = pole_of_inaccessibility(comp, planet, is_mountain);
        let pos = planet.positions[anchor_idx];
        if mtn_anchors.iter().any(|&a| a.dot(pos) > min_mtn_sep) {
            continue;
        }
        mtn_anchors.push(pos);
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let area_norm = comp.len() as f32 / level_area_scale;
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Continent);
        let text = if area_norm >= 36.0 {
            format!("{} MOUNTAINS", base.to_uppercase())
        } else if area_norm >= 16.0 {
            format!("{} RANGE", base.to_uppercase())
        } else {
            format!("{base} Highlands")
        };
        labels.push(MapLabel {
            text,
            category: LabelCategory::MountainRange,
            pos,
            lat_rad,
            lon_rad,
            priority: 520.0 + area_norm * 3.5,
            min_zoom: if area_norm >= 28.0 { 1.15 } else { 1.85 },
        });
    }

    // ------------------------------------------------------------------------
    // 7. Deserts & High Plateaus (arid Köppen components + high flat plateaus)
    // ------------------------------------------------------------------------
    let is_desert = |i: usize| -> bool {
        let b = planet.biome.get(i).copied().unwrap_or(0);
        planet.elevation[i] > sea_level && !is_lake(i) && (b == 4 || b == 5)
    };
    let mut desert_comps = connected_components(n, &planet.neighbors, is_desert);
    desert_comps.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    let min_desert_cells = (18.0 * level_area_scale).round() as usize;
    let mut desert_anchors: Vec<Vec3> = Vec::new();
    let min_desert_sep = 22.0_f32.to_radians().cos();
    for comp in &desert_comps {
        if comp.len() < min_desert_cells || desert_anchors.len() >= 12 {
            break;
        }
        let anchor_idx = pole_of_inaccessibility(comp, planet, is_desert);
        let pos = planet.positions[anchor_idx];
        if desert_anchors.iter().any(|&a| a.dot(pos) > min_desert_sep) {
            continue;
        }
        desert_anchors.push(pos);
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let area_norm = comp.len() as f32 / level_area_scale;
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Continent);
        let text = if area_norm >= 48.0 {
            format!("{} DESERT", base.to_uppercase())
        } else {
            format!("{base} Desert")
        };
        labels.push(MapLabel {
            text,
            category: LabelCategory::DesertOrPlateau,
            pos,
            lat_rad,
            lon_rad,
            priority: 490.0 + area_norm * 2.5,
            min_zoom: if area_norm >= 45.0 { 1.10 } else { 1.85 },
        });
    }

    // High flat plateaus (`1200..2600 m` with low neighbor relief)
    let is_plateau = |i: usize| -> bool {
        let z = planet.elevation[i] - sea_level;
        if !(1200.0..=2650.0).contains(&z) || is_lake(i) {
            return false;
        }
        let mut max_diff = 0.0_f32;
        for &nbr in &planet.neighbors[i] {
            if nbr != NO_NEIGHBOR {
                max_diff = max_diff.max((planet.elevation[nbr as usize] - planet.elevation[i]).abs());
            }
        }
        max_diff < 520.0
    };
    let mut plat_comps = connected_components(n, &planet.neighbors, is_plateau);
    plat_comps.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    let min_plat_cells = (12.0 * level_area_scale).round() as usize;
    for comp in plat_comps.iter().take(8) {
        if comp.len() < min_plat_cells {
            break;
        }
        let anchor_idx = pole_of_inaccessibility(comp, planet, is_plateau);
        let pos = planet.positions[anchor_idx];
        if desert_anchors.iter().any(|&a| a.dot(pos) > min_desert_sep) {
            continue;
        }
        desert_anchors.push(pos);
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let area_norm = comp.len() as f32 / level_area_scale;
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Continent);
        labels.push(MapLabel {
            text: format!("{base} Plateau"),
            category: LabelCategory::DesertOrPlateau,
            pos,
            lat_rad,
            lon_rad,
            priority: 440.0 + area_norm * 2.2,
            min_zoom: 1.95,
        });
    }

    // ------------------------------------------------------------------------
    // 8. Bays, Gulfs & Straits (concave coastal water indentations & narrow channels)
    // ------------------------------------------------------------------------
    let mut bay_candidates: Vec<(usize, u8, bool)> = Vec::new();
    for i in 0..n {
        if planet.elevation[i] > sea_level || is_lake(i) {
            continue;
        }
        let mut land_nbrs = 0u8;
        let mut land_dirs: Vec<Vec3> = Vec::new();
        for &nbr in &planet.neighbors[i] {
            if nbr != NO_NEIGHBOR {
                let ni = nbr as usize;
                if planet.elevation[ni] > sea_level && !is_lake(ni) {
                    land_nbrs += 1;
                    land_dirs.push((planet.positions[ni] - planet.positions[i]).normalize_or_zero());
                }
            }
        }
        if land_nbrs >= 3 {
            // If two opposing land neighbors flank this water cell, it's a Strait; otherwise a Bay/Gulf.
            let mut is_strait = false;
            for a in 0..land_dirs.len() {
                for b in (a + 1)..land_dirs.len() {
                    if land_dirs[a].dot(land_dirs[b]) < -0.55 {
                        is_strait = true;
                    }
                }
            }
            bay_candidates.push((i, land_nbrs, is_strait));
        }
    }
    bay_candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut bay_anchors: Vec<Vec3> = Vec::new();
    let min_bay_sep = 16.0_f32.to_radians().cos();
    for (idx, score, is_strait) in bay_candidates {
        if bay_anchors.len() >= 18 {
            break;
        }
        let pos = planet.positions[idx];
        if pos.y.abs() > 0.88 || bay_anchors.iter().any(|&a| a.dot(pos) > min_bay_sep) {
            continue;
        }
        bay_anchors.push(pos);
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Ocean);
        let text = if is_strait {
            format!("{base} Strait")
        } else if score >= 4 {
            format!("Gulf of {base}")
        } else {
            format!("{base} Bay")
        };
        labels.push(MapLabel {
            text,
            category: LabelCategory::BayOrStrait,
            pos,
            lat_rad,
            lon_rad,
            priority: 310.0 + (score as f32) * 14.0,
            min_zoom: 2.15,
        });
    }

    // ------------------------------------------------------------------------
    // 9. Small Islands / Archipelagos & Protruding Peninsulas
    // ------------------------------------------------------------------------
    let mut pen_anchors: Vec<Vec3> = Vec::new();
    let min_pen_sep = 17.0_f32.to_radians().cos();
    // Small islands below the major island threshold (`3..14` L6 cells)
    let min_small_isle = (3.0 * level_area_scale).round() as usize;
    for comp in &sorted_land {
        if comp.len() >= min_island_cells || comp.len() < min_small_isle {
            continue;
        }
        if pen_anchors.len() >= 14 {
            break;
        }
        let anchor_idx = pole_of_inaccessibility(comp, planet, is_dry_land);
        let pos = planet.positions[anchor_idx];
        if pen_anchors.iter().any(|&a| a.dot(pos) > min_pen_sep) {
            continue;
        }
        pen_anchors.push(pos);
        let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
        let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Continent);
        labels.push(MapLabel {
            text: format!("{base} Islands"),
            category: LabelCategory::IslandOrPeninsula,
            pos,
            lat_rad,
            lon_rad,
            priority: 295.0 + (comp.len() as f32 / level_area_scale) * 4.0,
            min_zoom: 2.35,
        });
    }
    // Protruding coastal peninsulas/capes (`>= 4` ocean neighbors on dry land)
    for i in 0..n {
        if pen_anchors.len() >= 22 {
            break;
        }
        if !is_dry_land(i) {
            continue;
        }
        let ocean_nbrs = planet.neighbors[i]
            .iter()
            .filter(|&&nbr| nbr != NO_NEIGHBOR && planet.elevation[nbr as usize] <= sea_level)
            .count();
        if ocean_nbrs >= 4 {
            let pos = planet.positions[i];
            if pos.y.abs() > 0.85 || pen_anchors.iter().any(|&a| a.dot(pos) > min_pen_sep) {
                continue;
            }
            pen_anchors.push(pos);
            let (lat_rad, lon_rad) = vec3_to_lat_lon(pos);
            let base = generate_unique_name(&mut rng, &mut used_names, NameStyle::Continent);
            labels.push(MapLabel {
                text: format!("{base} Peninsula"),
                category: LabelCategory::IslandOrPeninsula,
                pos,
                lat_rad,
                lon_rad,
                priority: 275.0,
                min_zoom: 2.55,
            });
        }
    }

    // Deterministic priority-first ordering for fast 2D collision culling.
    labels.sort_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| a.text.cmp(&b.text))
    });
    labels
}

fn connected_components<F>(n: usize, neighbors: &[[u32; 6]], pred: F) -> Vec<Vec<usize>>
where
    F: Fn(usize) -> bool,
{
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    for start in 0..n {
        if visited[start] || !pred(start) {
            continue;
        }
        visited[start] = true;
        let mut comp = Vec::new();
        let mut stack = vec![start];
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &nbr in &neighbors[u] {
                if nbr != NO_NEIGHBOR {
                    let ni = nbr as usize;
                    if !visited[ni] && pred(ni) {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
        components.push(comp);
    }
    components
}

/// Multi-source BFS inward from component boundary vertices to find interior depth in hops.
fn interior_bfs_distances<F>(comp: &[usize], planet: &PhysicalPlanet, pred: F) -> Vec<u16>
where
    F: Fn(usize) -> bool,
{
    let n = planet.positions.len();
    let mut dist = vec![u16::MAX; n];
    let mut queue = VecDeque::new();

    for &u in comp {
        let is_boundary = planet.neighbors[u]
            .iter()
            .any(|&nbr| nbr != NO_NEIGHBOR && !pred(nbr as usize));
        if is_boundary {
            dist[u] = 0;
            queue.push_back(u);
        }
    }
    if queue.is_empty() && !comp.is_empty() {
        dist[comp[0]] = 0;
        queue.push_back(comp[0]);
    }

    while let Some(u) = queue.pop_front() {
        let next_d = dist[u].saturating_add(1);
        for &nbr in &planet.neighbors[u] {
            if nbr != NO_NEIGHBOR {
                let ni = nbr as usize;
                if pred(ni) && dist[ni] == u16::MAX {
                    dist[ni] = next_d;
                    queue.push_back(ni);
                }
            }
        }
    }
    dist
}

/// Returns the vertex inside `comp` farthest from its boundary (spherical pole of inaccessibility),
/// breaking ties toward the component's spherical centroid.
fn pole_of_inaccessibility<F>(comp: &[usize], planet: &PhysicalPlanet, pred: F) -> usize
where
    F: Fn(usize) -> bool,
{
    let dist = interior_bfs_distances(comp, planet, pred);
    let centroid = comp
        .iter()
        .fold(Vec3::ZERO, |acc, &i| acc + planet.positions[i])
        .normalize_or(planet.positions[comp[0]]);

    let mut best_idx = comp[0];
    let mut best_dist = 0u16;
    let mut best_dot = f32::NEG_INFINITY;
    for &u in comp {
        let d = if dist[u] == u16::MAX { 0 } else { dist[u] };
        let dot = planet.positions[u].dot(centroid);
        if d > best_dist || (d == best_dist && dot > best_dot) {
            best_dist = d;
            best_dot = dot;
            best_idx = u;
        }
    }
    best_idx
}

#[derive(Clone, Copy)]
enum NameStyle {
    Continent,
    Ocean,
    Lake,
    River,
    Volcano,
}

fn generate_unique_name(
    rng: &mut ChaCha8Rng,
    used: &mut HashSet<String>,
    style: NameStyle,
) -> String {
    const ONSETS_CONT: &[&str] = &[
        "Al", "Ar", "Au", "Bel", "Cal", "Cor", "Dal", "El", "Er", "Hal", "Il", "Kal", "Kor",
        "Lor", "Mar", "Mer", "Nor", "Or", "Sal", "Sol", "Tal", "Thal", "Val", "Vel", "Ver", "Zor",
    ];
    const MIDS_CONT: &[&str] = &[
        "a", "an", "ar", "el", "en", "er", "i", "il", "in", "o", "or", "ul", "un",
    ];
    const ENDS_CONT: &[&str] = &[
        "ia", "ea", "or", "on", "ara", "era", "oria", "land", "mark", "is", "en", "os", "ura",
    ];

    const ONSETS_WATER: &[&str] = &[
        "Ae", "Al", "Az", "Cal", "Cas", "Cer", "Del", "Er", "Hal", "Ion", "Kal", "Lyr", "Mar",
        "Mir", "Ner", "Or", "Pel", "Sar", "Sel", "Sil", "Sol", "Thal", "Tir", "Val", "Ver", "Zeph",
    ];
    const ENDS_OCEAN: &[&str] = &[
        "ic", "ian", "ean", "ara", "or", "is", "os", "al", "on", "in", "en",
    ];
    const ENDS_RIVER: &[&str] = &[
        "ane", "ara", "en", "er", "es", "in", "is", "on", "or", "ova", "ula", "una",
    ];

    for _ in 0..32 {
        let candidate = match style {
            NameStyle::Continent => {
                let a = ONSETS_CONT[rng.random_range(0..ONSETS_CONT.len())];
                let c = ENDS_CONT[rng.random_range(0..ENDS_CONT.len())];
                if rng.random_bool(0.45) {
                    let b = MIDS_CONT[rng.random_range(0..MIDS_CONT.len())];
                    format!("{a}{b}{c}")
                } else {
                    format!("{a}{c}")
                }
            }
            NameStyle::Ocean => {
                let a = ONSETS_WATER[rng.random_range(0..ONSETS_WATER.len())];
                let b = MIDS_CONT[rng.random_range(0..MIDS_CONT.len())];
                let c = ENDS_OCEAN[rng.random_range(0..ENDS_OCEAN.len())];
                if rng.random_bool(0.55) {
                    format!("{a}{b}{c}")
                } else {
                    format!("{a}{c}")
                }
            }
            NameStyle::Lake => {
                let a = ONSETS_WATER[rng.random_range(0..ONSETS_WATER.len())];
                let c = ENDS_RIVER[rng.random_range(0..ENDS_RIVER.len())];
                format!("{a}{c}")
            }
            NameStyle::River => {
                let a = ONSETS_WATER[rng.random_range(0..ONSETS_WATER.len())];
                let c = ENDS_RIVER[rng.random_range(0..ENDS_RIVER.len())];
                if rng.random_bool(0.35) {
                    let b = MIDS_CONT[rng.random_range(0..MIDS_CONT.len())];
                    format!("{a}{b}{c}")
                } else {
                    format!("{a}{c}")
                }
            }
            NameStyle::Volcano => {
                const ONSETS_VOLC: &[&str] = &[
                    "Ash", "Cal", "Cor", "Drak", "Et", "Fu", "Hek", "Kal", "Kar", "Kil", "Krak",
                    "Mag", "Mor", "Ny", "Or", "Pel", "Pyr", "Ran", "Sak", "Sol", "Stav", "Sur",
                    "Tamb", "Teb", "Ves", "Vul",
                ];
                const ENDS_VOLC: &[&str] = &[
                    "a", "an", "ar", "at", "en", "er", "ia", "in", "is", "o", "on", "or", "os",
                    "ra", "ta", "un", "us",
                ];
                let a = ONSETS_VOLC[rng.random_range(0..ONSETS_VOLC.len())];
                let c = ENDS_VOLC[rng.random_range(0..ENDS_VOLC.len())];
                if rng.random_bool(0.35) {
                    let b = MIDS_CONT[rng.random_range(0..MIDS_CONT.len())];
                    format!("{a}{b}{c}")
                } else {
                    format!("{a}{c}")
                }
            }
        };
        if used.insert(candidate.clone()) {
            return candidate;
        }
    }

    let fallback = format!("Terra-{}", used.len() + 1);
    used.insert(fallback.clone());
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    #[test]
    fn physical_labels_are_deterministic_and_cover_oceans_continents_and_rivers() {
        let w1 = World::new(2026_0101);
        let w2 = World::new(2026_0101);

        assert!(!w1.labels.is_empty(), "Expected geographic labels on default planet");
        assert_eq!(w1.labels.len(), w2.labels.len());
        for (a, b) in w1.labels.iter().zip(w2.labels.iter()) {
            assert_eq!(a.text, b.text, "Label naming must be 100% deterministic");
            assert_eq!(a.category, b.category);
        }

        let has_ocean = w1.labels.iter().any(|l| l.category == LabelCategory::Ocean);
        let has_cont = w1.labels.iter().any(|l| l.category == LabelCategory::Continent);
        let has_river = w1.labels.iter().any(|l| l.category == LabelCategory::River);
        let has_volcano = w1.labels.iter().any(|l| l.category == LabelCategory::Volcano);
        assert!(has_ocean, "Expected at least one Ocean label");
        assert!(has_cont, "Expected at least one Continent label");
        assert!(has_river, "Expected at least one River label");
        assert!(has_volcano, "Expected at least one Volcano label");
    }
}
