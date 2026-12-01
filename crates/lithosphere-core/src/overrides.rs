//! Non-destructive hybrid user edit deltas (`OverrideLayer`) and spherical brush tools.
//!
//! Never mutates procedural tectonic arrays destructively: user strokes accumulate into
//! `OverrideLayer`, and downstream hydrology + climate stages re-evaluate cleanly on top.

use crate::sphere::NO_NEIGHBOR;
use crate::world::PhysicalPlanet;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Interactive brush modes available in the `Terrain & Climate` panel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PaintBrushTool {
    /// Standard camera orbit/pan navigation (no painting).
    #[default]
    Navigate,
    /// Raises terrain smoothly within the brush radius.
    Raise,
    /// Lowers terrain smoothly within the brush radius.
    Lower,
    /// Flattens terrain smoothly toward the elevation sampled at stroke start.
    Flatten,
    /// Smooths jagged terrain toward its local neighborhood average.
    Smooth,
    /// Locks cells against hydraulic/thermal erosion.
    LockRegion,
    /// Unlocks cells so erosion can reshape them again.
    UnlockRegion,
}

impl PaintBrushTool {
    pub const ALL: [Self; 7] = [
        Self::Navigate,
        Self::Raise,
        Self::Lower,
        Self::Flatten,
        Self::Smooth,
        Self::LockRegion,
        Self::UnlockRegion,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Navigate => "Navigate",
            Self::Raise => "Raise",
            Self::Lower => "Lower",
            Self::Flatten => "Flatten",
            Self::Smooth => "Smooth",
            Self::LockRegion => "Lock",
            Self::UnlockRegion => "Unlock",
        }
    }

    pub const fn is_paint_mode(self) -> bool {
        !matches!(self, Self::Navigate)
    }
}

/// Non-destructive user edit delta layer (ARCHITECTURE.md §4.2).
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

    /// Ensures delta vectors match `vertex_count` cleanly.
    pub fn resize(&mut self, vertex_count: usize) {
        self.elevation_deltas.resize(vertex_count, 0.0);
        self.locked_cells.resize(vertex_count, false);
    }

    /// Resets all elevation deltas and cell locks without touching tectonics.
    pub fn clear_terrain_edits(&mut self) {
        self.elevation_deltas.fill(0.0);
        self.locked_cells.fill(false);
    }

    /// Returns the number of cells with non-zero user elevation edits.
    pub fn edited_cell_count(&self) -> usize {
        self.elevation_deltas
            .iter()
            .filter(|&&d| d.abs() > 0.5)
            .count()
    }

    /// Returns the number of erosion-locked cells.
    pub fn locked_cell_count(&self) -> usize {
        self.locked_cells.iter().filter(|&&l| l).count()
    }

    /// Applies a single spherical brush stamp at unit-sphere `center` using smooth cosine falloff.
    ///
    /// - `radius_rad`: angular brush radius on the unit sphere (radians, e.g. `0.02..0.25`).
    /// - `strength`: normalized intensity (`0.05..1.0`).
    /// - `flatten_target_m`: target elevation (meters) used only when `tool == PaintBrushTool::Flatten`.
    /// - `base_elevation`: underlying tectonic elevation array (never mutated).
    ///
    /// Returns `true` if at least one cell was modified.
    pub fn apply_brush_stamp(
        &mut self,
        planet: &PhysicalPlanet,
        base_elevation: &[f32],
        center: Vec3,
        tool: PaintBrushTool,
        radius_rad: f32,
        strength: f32,
        flatten_target_m: f32,
    ) -> bool {
        if !tool.is_paint_mode() || planet.positions.is_empty() {
            return false;
        }

        let n = planet.positions.len();
        self.resize(n);

        let radius = radius_rad.clamp(0.008, 0.35);
        let cos_r = radius.cos();
        let strength = strength.clamp(0.05, 1.0);
        let center = center.normalize_or(Vec3::Y);

        // Collect cells inside the spherical cap around `center`.
        let mut affected: Vec<(usize, f32)> = Vec::new();
        for (i, &pos) in planet.positions.iter().enumerate() {
            let d = pos.dot(center);
            if d >= cos_r {
                let ang = d.clamp(-1.0, 1.0).acos();
                let u = (ang / radius).clamp(0.0, 1.0);
                // Smooth C1 cosine bell falloff (1.0 at center -> 0.0 at rim).
                let falloff = 0.5 * (1.0 + (u * std::f32::consts::PI).cos());
                if falloff > 1e-4 {
                    affected.push((i, falloff));
                }
            }
        }

        if affected.is_empty() {
            return false;
        }

        match tool {
            PaintBrushTool::Navigate => false,
            PaintBrushTool::Raise => {
                let delta_scale = 420.0 * strength;
                for (i, w) in affected {
                    self.elevation_deltas[i] =
                        (self.elevation_deltas[i] + delta_scale * w).clamp(-12_000.0, 12_000.0);
                }
                true
            }
            PaintBrushTool::Lower => {
                let delta_scale = 420.0 * strength;
                for (i, w) in affected {
                    self.elevation_deltas[i] =
                        (self.elevation_deltas[i] - delta_scale * w).clamp(-12_000.0, 12_000.0);
                }
                true
            }
            PaintBrushTool::Flatten => {
                let rate = (0.45 * strength).clamp(0.05, 0.75);
                for (i, w) in affected {
                    let cur = base_elevation[i] + self.elevation_deltas[i];
                    let diff = flatten_target_m - cur;
                    self.elevation_deltas[i] =
                        (self.elevation_deltas[i] + diff * rate * w).clamp(-12_000.0, 12_000.0);
                }
                true
            }
            PaintBrushTool::Smooth => {
                // Compute neighborhood average from current base + override elevation before writing.
                let rate = (0.50 * strength).clamp(0.05, 0.75);
                let mut updates = Vec::with_capacity(affected.len());
                for &(i, w) in &affected {
                    let mut sum = 0.0_f32;
                    let mut cnt = 0.0_f32;
                    for &nbr in &planet.neighbors[i] {
                        if nbr != NO_NEIGHBOR {
                            let ni = nbr as usize;
                            sum += base_elevation[ni] + self.elevation_deltas[ni];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let cur = base_elevation[i] + self.elevation_deltas[i];
                        let avg = sum / cnt;
                        updates.push((i, (avg - cur) * rate * w));
                    }
                }
                for (i, dz) in updates {
                    self.elevation_deltas[i] =
                        (self.elevation_deltas[i] + dz).clamp(-12_000.0, 12_000.0);
                }
                true
            }
            PaintBrushTool::LockRegion => {
                for (i, w) in affected {
                    if w > 0.12 {
                        self.locked_cells[i] = true;
                    }
                }
                true
            }
            PaintBrushTool::UnlockRegion => {
                for (i, w) in affected {
                    if w > 0.12 {
                        self.locked_cells[i] = false;
                    }
                }
                true
            }
        }
    }
}
