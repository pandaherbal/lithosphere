//! `lithosphere-core`: Pure Rust planetary simulation & spherical geometry library.
//!
//! Zero GUI or `wgpu` dependencies by design.

pub mod projection;
pub mod sphere;
pub mod world;

pub use projection::{
    FlatProjection, MAX_MERCATOR_LAT_RAD, ROBINSON_PDFE, ROBINSON_PLEN, ROBINSON_Y_SCALE,
    SeamSplitMesh, SeamSplitVertex, robinson_table_eval, solve_mollweide_theta,
    unproject_to_sphere,
};
pub use sphere::{
    Icosphere, NO_NEIGHBOR, format_lat_lon, lat_lon_to_vec3, vec3_to_lat_lon, vec3_to_lat_lon_deg,
};
pub use world::{
    CrustType, DEFAULT_SUBDIVISION_LEVEL, DirtyStages, OverrideLayer, PhysicalPlanet, PoliticalEra,
    PoliticalLayer, World,
};
