//! Top-level world data model using Structure-of-Arrays (SoA) layout.

use crate::sphere::{Icosphere, NO_NEIGHBOR, vec3_to_lat_lon_deg};
use glam::Vec3;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Default live simulation subdivision level (`40,962` vertices).
pub const DEFAULT_SUBDIVISION_LEVEL: u8 = 6;

/// Top-level container for a Lithosphere world.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct World {
    pub seed: u64,
    pub physical: PhysicalPlanet,
    pub overrides: OverrideLayer,
    /// `None` when Uninhabited / Physical Only (populated in Phase 6).
    pub political: Option<PoliticalLayer>,
}

impl World {
    /// Creates a new deterministic world at the default Level-6 resolution.
    pub fn new(seed: u64) -> Self {
        Self::with_level(seed, DEFAULT_SUBDIVISION_LEVEL)
    }

    /// Creates a new deterministic world at the specified icosphere subdivision level.
    pub fn with_level(seed: u64, level: u8) -> Self {
        let physical = PhysicalPlanet::new(level, seed);
        let vertex_count = physical.positions.len();
        Self {
            seed,
            physical,
            overrides: OverrideLayer::new(vertex_count),
            political: None,
        }
    }

    /// Deterministically derives a new seed from the current seed using `ChaCha8Rng`.
    pub fn next_deterministic_seed(current_seed: u64) -> u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(current_seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        rng.random::<u64>()
    }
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

        // Provide a simple latitude baseline temperature for Phase 1 telemetry readability.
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

/// Non-destructive user edit deltas (populated interactively starting in Phase 4).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OverrideLayer {
    pub plate_overrides: HashMap<u32, u16>,
    pub elevation_deltas: Vec<f32>,
    pub country_overrides: HashMap<u32, u16>,
    pub locked_cells: Vec<bool>,
}

impl OverrideLayer {
    pub fn new(vertex_count: usize) -> Self {
        Self {
            plate_overrides: HashMap::new(),
            elevation_deltas: vec![0.0; vertex_count],
            country_overrides: HashMap::new(),
            locked_cells: vec![false; vertex_count],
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_initializes_level_6_soa_consistently() {
        let world = World::new(42);
        let n = world.physical.positions.len();
        assert_eq!(world.physical.level, 6);
        assert_eq!(n, 40_962);
        assert_eq!(world.physical.neighbors.len(), n);
        assert_eq!(world.physical.elevation.len(), n);
        assert_eq!(world.physical.plate_id.len(), n);
        assert_eq!(world.physical.temperature.len(), n);
        assert_eq!(world.overrides.elevation_deltas.len(), n);
        assert!(world.political.is_none());
    }

    #[test]
    fn seed_derivation_is_deterministic() {
        let a = World::next_deterministic_seed(12345);
        let b = World::next_deterministic_seed(12345);
        assert_eq!(a, b);
        assert_ne!(a, 12345);
    }
}
