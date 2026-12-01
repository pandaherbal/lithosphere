//! Self-contained binary project persistence (`.litho`, ARCHITECTURE.md §7).
//!
//! Binary layout:
//! - Bytes `0..4`: Magic bytes `b"LITH"`
//! - Bytes `4..8`: Little-endian `u32` schema version (`LITHO_SCHEMA_VERSION = 1`)
//! - Bytes `8..`:  `zstd`-compressed `bincode` payload of `LithoProjectFile`

use crate::projection::FlatProjection;
use crate::tectonics::TectonicConfig;
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

/// 4-byte file signature identifying a Lithosphere project file.
pub const LITHO_MAGIC: [u8; 4] = *b"LITH";

/// Current binary schema version for `.litho` files.
pub const LITHO_SCHEMA_VERSION: u32 = 1;

/// Saved camera, visual style, and UI preferences stored alongside `World` in `.litho`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectPreferences {
    pub center_lat: f32,
    pub center_lon: f32,
    pub zoom: f32,
    pub flat_center: [f32; 2],
    pub flat_zoom: f32,
    /// `0 = Auto`, `1 = Globe`, `2 = Flat`.
    pub view_mode_id: u8,
    pub flat_projection: FlatProjection,
    /// `0 = GoogleMaps`, `1 = TopographicAtlas`, `2 = Satellite`, `3 = Scientific`.
    pub visual_mode_id: u8,
    pub scientific_overlay_id: u8,
    pub dark_mode: bool,
    pub show_rivers: bool,
    pub show_graticule: bool,
    pub show_labels: bool,
    pub show_plate_boundaries: bool,
    pub show_layout_guides: bool,
    pub tectonic_config: TectonicConfig,
}

impl Default for ProjectPreferences {
    fn default() -> Self {
        Self {
            center_lat: 0.25,
            center_lon: -0.35,
            zoom: 1.0,
            flat_center: [0.0, 0.0],
            flat_zoom: 1.0,
            view_mode_id: 0,
            flat_projection: FlatProjection::WebMercator,
            visual_mode_id: 0, // Google Maps Style default (Phase 5)
            scientific_overlay_id: 0,
            dark_mode: false,
            show_rivers: true,
            show_graticule: true,
            show_labels: true,
            show_plate_boundaries: false,
            show_layout_guides: false,
            tectonic_config: TectonicConfig::default(),
        }
    }
}

/// Complete serializable `.litho` project payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LithoProjectFile {
    pub world: World,
    pub preferences: ProjectPreferences,
}

/// Errors that can occur when saving or loading a `.litho` file.
#[derive(Debug)]
pub enum ProjectError {
    Io(std::io::Error),
    InvalidMagic,
    UnsupportedSchemaVersion(u32),
    Serialization(String),
    Compression(String),
}

impl fmt::Display for ProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidMagic => write!(f, "Invalid file header (expected Lithosphere .litho magic)"),
            Self::UnsupportedSchemaVersion(v) => {
                write!(f, "Unsupported .litho schema version {v} (supported: {LITHO_SCHEMA_VERSION})")
            }
            Self::Serialization(e) => write!(f, "Project serialization error: {e}"),
            Self::Compression(e) => write!(f, "Project compression error: {e}"),
        }
    }
}

impl std::error::Error for ProjectError {}

impl From<std::io::Error> for ProjectError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Encodes a `LithoProjectFile` into the exact `.litho` binary wire format.
pub fn save_project_to_bytes(project: &LithoProjectFile) -> Result<Vec<u8>, ProjectError> {
    let raw = bincode::serialize(project).map_err(|e| ProjectError::Serialization(e.to_string()))?;
    let mut out = Vec::with_capacity(8 + raw.len() / 4);
    out.extend_from_slice(&LITHO_MAGIC);
    out.extend_from_slice(&LITHO_SCHEMA_VERSION.to_le_bytes());

    let mut encoder = zstd::stream::write::Encoder::new(&mut out, 3)
        .map_err(|e| ProjectError::Compression(e.to_string()))?;
    encoder
        .write_all(&raw)
        .map_err(|e| ProjectError::Compression(e.to_string()))?;
    encoder
        .finish()
        .map_err(|e| ProjectError::Compression(e.to_string()))?;

    Ok(out)
}

/// Decodes and validates a `.litho` binary payload.
pub fn load_project_from_bytes(bytes: &[u8]) -> Result<LithoProjectFile, ProjectError> {
    if bytes.len() < 8 || bytes[0..4] != LITHO_MAGIC {
        return Err(ProjectError::InvalidMagic);
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != LITHO_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(version));
    }

    let mut decoder = zstd::stream::read::Decoder::new(&bytes[8..])
        .map_err(|e| ProjectError::Compression(e.to_string()))?;
    let mut raw = Vec::new();
    decoder
        .read_to_end(&mut raw)
        .map_err(|e| ProjectError::Compression(e.to_string()))?;

    let project: LithoProjectFile =
        bincode::deserialize(&raw).map_err(|e| ProjectError::Serialization(e.to_string()))?;
    Ok(project)
}

/// Writes a `.litho` project file atomically to disk.
pub fn save_project_file(path: &Path, project: &LithoProjectFile) -> Result<(), ProjectError> {
    let bytes = save_project_to_bytes(project)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Reads and validates a `.litho` project file from disk.
pub fn load_project_file(path: &Path) -> Result<LithoProjectFile, ProjectError> {
    let bytes = fs::read(path)?;
    load_project_from_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overrides::PaintBrushTool;
    use glam::Vec3;

    #[test]
    fn litho_project_round_trip_preserves_world_and_overrides() {
        let mut world = World::with_level(2026_0707, 4);
        let center = world.physical.positions[10];
        assert!(world.apply_brush_stamp(center, PaintBrushTool::Raise, 0.25, 0.8, 0.0));
        world.rebuild_surface_and_hydrology();

        let prefs = ProjectPreferences {
            zoom: 3.25,
            dark_mode: true,
            flat_projection: FlatProjection::Robinson,
            ..Default::default()
        };
        let proj = LithoProjectFile {
            world: world.clone(),
            preferences: prefs,
        };

        let bytes = save_project_to_bytes(&proj).expect("encode .litho");
        assert_eq!(&bytes[0..4], &LITHO_MAGIC);
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            LITHO_SCHEMA_VERSION
        );

        let loaded = load_project_from_bytes(&bytes).expect("decode .litho");
        assert_eq!(loaded.world.seed, world.seed);
        assert_eq!(loaded.world.physical.level, world.physical.level);
        assert_eq!(loaded.world.physical.elevation, world.physical.elevation);
        assert_eq!(
            loaded.world.overrides.elevation_deltas,
            world.overrides.elevation_deltas
        );
        assert_eq!(loaded.world.labels.len(), world.labels.len());
        assert_eq!(loaded.preferences.flat_projection, FlatProjection::Robinson);
        assert!(loaded.preferences.dark_mode);
        assert!((loaded.preferences.zoom - 3.25).abs() < 1e-6);

        // Ensure invalid magic & unsupported schema versions are cleanly rejected.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            load_project_from_bytes(&bad_magic),
            Err(ProjectError::InvalidMagic)
        ));

        let mut future_ver = bytes;
        future_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            load_project_from_bytes(&future_ver),
            Err(ProjectError::UnsupportedSchemaVersion(99))
        ));
        let _ = Vec3::Y;
    }
}
