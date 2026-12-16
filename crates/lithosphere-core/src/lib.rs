//! `lithosphere-core`: Pure Rust planetary simulation & spherical geometry library.
//!
//! Zero GUI or `wgpu` dependencies by design.

pub mod climate;
pub mod export;
pub mod geography;
pub mod hydrology;
pub mod overrides;
pub mod project;
pub mod projection;
pub mod sphere;
pub mod tectonics;
pub mod world;

pub use climate::{ClimateConfig, ClimateDiagnostics, KoppenBiome, classify_koppen, simulate_climate};
pub use export::{
    ExportError, ExportVisualStyle, OutlineElevationMode, OutlineExportLayers,
    ProjectionExportConfig, SphereTriSampler, XyzTileExportConfig, count_xyz_tiles,
    export_geojson, export_heightmap_16bit_png, export_heightmap_16bit_png_with_meridian,
    export_projection_png, export_vector_svg, export_xyz_tiles,
};
pub use geography::{LabelCategory, MapLabel, extract_physical_labels};
pub use hydrology::{
    HydrologyConfig, HydrologyData, LakeKind, Lithology, RiverPoint, RiverPolyline,
    priority_flood_fill, river_segment_crosses_antimeridian, river_segment_crosses_seam,
    run_hydrology_pass_1, run_hydrology_pass_2,
};
pub use overrides::{OverrideLayer, PaintBrushTool};
pub use project::{
    LITHO_MAGIC, LITHO_SCHEMA_VERSION, LithoProjectFile, ProjectError, ProjectPreferences,
    load_project_file, load_project_from_bytes, save_project_file, save_project_to_bytes,
};
pub use projection::{
    FlatProjection, MAX_MERCATOR_LAT_RAD, ROBINSON_PDFE, ROBINSON_PLEN, ROBINSON_Y_SCALE,
    SeamSplitMesh, SeamSplitVertex, find_optimal_central_meridian, robinson_table_eval,
    solve_mollweide_theta, unproject_to_sphere, wrap_longitude,
};
pub use sphere::{
    Icosphere, NO_NEIGHBOR, format_lat_lon, lat_lon_to_vec3, vec3_to_lat_lon, vec3_to_lat_lon_deg,
};
pub use tectonics::{
    MAX_ELEVATION_M, MIN_ELEVATION_M, MantleHotspot, PlateCell, TectonicConfig, TectonicPlate,
    TectonicState, Volcano, VolcanoActivity, VolcanoKind, WilsonStatus, WorldStartMode,
    compute_force_driven_poles, enforce_no_net_rotation, initialize_tectonics,
    oceanic_subsidence_depth, step_tectonics,
};
pub use world::{
    CrustType, DEFAULT_SUBDIVISION_LEVEL, DirtyStages, HIGH_RES_SUBDIVISION_LEVEL,
    MAX_SUBDIVISION_LEVEL, PhysicalPlanet, PoliticalEra, PoliticalLayer, World,
};
