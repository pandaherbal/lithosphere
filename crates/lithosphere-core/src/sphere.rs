//! Subdivided icosphere mesh, adjacency graph, and spherical coordinate utilities.
//!
//! Coordinate convention (right-handed, Y-up):
//! - `+Y` is the North Pole (`lat = +90°`), `-Y` is the South Pole (`lat = -90°`).
//! - `+Z` is the Prime Meridian at the Equator (`lat = 0°, lon = 0°`).
//! - `+X` is `lat = 0°, lon = +90°E` (East is to the right when facing `+Z`).
//! - `-Z` is the Antimeridian (`lat = 0°, lon = ±180°`).

use glam::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;

/// Sentinel value marking an unused neighbor slot (slot 5 on the 12 pentagon vertices).
pub const NO_NEIGHBOR: u32 = u32::MAX;

/// A unit-radius subdivided icosphere with outward CCW triangle winding and
/// cyclically ordered per-vertex neighbor adjacency.
#[derive(Debug, Clone)]
pub struct Icosphere {
    pub level: u8,
    pub positions: Vec<Vec3>,
    pub neighbors: Vec<[u32; 6]>,
    pub triangles: Vec<[u32; 3]>,
}

impl Icosphere {
    /// Generates a subdivided icosphere at the requested subdivision `level`.
    ///
    /// - Level 0: 12 vertices, 20 triangles
    /// - Level 6: 40,962 vertices, 81,920 triangles (default live resolution)
    /// - Level 7: 163,842 vertices, 327,680 triangles (high-res option)
    pub fn new(level: u8) -> Self {
        let (mut positions, mut triangles) = base_icosahedron();

        for _ in 0..level {
            let mut midpoint_cache: HashMap<(u32, u32), u32> =
                HashMap::with_capacity(triangles.len() * 3 / 2);
            let mut next_triangles = Vec::with_capacity(triangles.len() * 4);

            for [a, b, c] in triangles {
                let ab = get_or_insert_midpoint(a, b, &mut positions, &mut midpoint_cache);
                let bc = get_or_insert_midpoint(b, c, &mut positions, &mut midpoint_cache);
                let ca = get_or_insert_midpoint(c, a, &mut positions, &mut midpoint_cache);

                next_triangles.push([a, ab, ca]);
                next_triangles.push([b, bc, ab]);
                next_triangles.push([c, ca, bc]);
                next_triangles.push([ab, bc, ca]);
            }

            triangles = next_triangles;
        }

        let neighbors = build_ordered_neighbors(&positions, &triangles);

        Self {
            level,
            positions,
            neighbors,
            triangles,
        }
    }

    /// Subdivides an existing `(positions, triangles)` spherical mesh by one level,
    /// returning `(next_positions, next_neighbors, next_triangles, edge_parents)` where
    /// `edge_parents[idx]` gives the `(parent_a, parent_b)` vertex indices for every newly
    /// created midpoint vertex `idx >= old_len` (allowing exact attribute interpolation).
    pub fn subdivide_once(
        positions: &[Vec3],
        triangles: &[[u32; 3]],
    ) -> (Vec<Vec3>, Vec<[u32; 6]>, Vec<[u32; 3]>, Vec<(u32, u32)>) {
        let mut next_positions = positions.to_vec();
        let mut midpoint_cache: HashMap<(u32, u32), u32> =
            HashMap::with_capacity(triangles.len() * 3 / 2);
        let mut next_triangles = Vec::with_capacity(triangles.len() * 4);
        let mut edge_parents: Vec<(u32, u32)> = Vec::with_capacity(triangles.len() * 3 / 2);

        let mut get_mid = |a: u32, b: u32| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoint_cache.get(&key) {
                return idx;
            }
            let mid = (next_positions[a as usize] + next_positions[b as usize]).normalize();
            let idx = next_positions.len() as u32;
            next_positions.push(mid);
            midpoint_cache.insert(key, idx);
            edge_parents.push((a, b));
            idx
        };

        for &[a, b, c] in triangles {
            let ab = get_mid(a, b);
            let bc = get_mid(b, c);
            let ca = get_mid(c, a);

            next_triangles.push([a, ab, ca]);
            next_triangles.push([b, bc, ab]);
            next_triangles.push([c, ca, bc]);
            next_triangles.push([ab, bc, ca]);
        }

        let next_neighbors = build_ordered_neighbors(&next_positions, &next_triangles);
        (next_positions, next_neighbors, next_triangles, edge_parents)
    }

    /// Returns the expected vertex count `10 * 4^level + 2` for a given subdivision level.
    #[inline]
    pub const fn expected_vertex_count(level: u8) -> usize {
        10 * (1usize << (2 * level as usize)) + 2
    }

    /// Returns the expected triangle count `20 * 4^level` for a given subdivision level.
    #[inline]
    pub const fn expected_triangle_count(level: u8) -> usize {
        20 * (1usize << (2 * level as usize))
    }

    /// Returns the expected undirected edge count `30 * 4^level` for a given subdivision level.
    #[inline]
    pub const fn expected_edge_count(level: u8) -> usize {
        30 * (1usize << (2 * level as usize))
    }

    /// Finds the index of the vertex closest to a unit direction vector using a
    /// greedy walk over the spherical adjacency graph.
    pub fn nearest_vertex(&self, dir: Vec3) -> u32 {
        let target = dir.normalize_or_zero();
        if target.length_squared() == 0.0 || self.positions.is_empty() {
            return 0;
        }

        // Start from the closest of the 12 base icosahedron vertices (indices 0..12).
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

        // Greedy hill-climb on the convex unit sphere until a local (and global) maximum is reached.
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

/// Converts `(lat_rad, lon_rad)` in radians to a unit sphere position.
///
/// - `lat_rad` in `[-PI/2, +PI/2]`
/// - `lon_rad` in `[-PI, +PI]`
#[inline]
pub fn lat_lon_to_vec3(lat_rad: f32, lon_rad: f32) -> Vec3 {
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();
    Vec3::new(cos_lat * sin_lon, sin_lat, cos_lat * cos_lon)
}

/// Converts a unit sphere position to `(lat_rad, lon_rad)` in radians.
/// Uses `atan2(y, hypot(x, z))` so polar latitudes retain full `f32` precision.
#[inline]
pub fn vec3_to_lat_lon(pos: Vec3) -> (f32, f32) {
    let p = pos.normalize_or_zero();
    let lat = p.y.atan2((p.x * p.x + p.z * p.z).sqrt());
    let lon = p.x.atan2(p.z);
    (lat, lon)
}

/// Converts a unit sphere position to `(lat_deg, lon_deg)` in degrees.
#[inline]
pub fn vec3_to_lat_lon_deg(pos: Vec3) -> (f32, f32) {
    let (lat, lon) = vec3_to_lat_lon(pos);
    (lat.to_degrees(), lon.to_degrees())
}

/// Formats latitude and longitude in degrees as a compact cartographic readout,
/// e.g. `34.12° N, 118.24° W`.
pub fn format_lat_lon(lat_deg: f32, lon_deg: f32) -> String {
    let ns = if lat_deg >= 0.0 { 'N' } else { 'S' };
    let ew = if lon_deg >= 0.0 { 'E' } else { 'W' };
    format!("{:05.2}° {}  {:06.2}° {}", lat_deg.abs(), ns, lon_deg.abs(), ew)
}

/// Constructs the 12 vertices and 20 outward-CCW triangles of a regular unit icosahedron.
fn base_icosahedron() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let phi = (1.0_f32 + 5.0_f32.sqrt()) * 0.5;

    let raw_vertices = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];

    let positions: Vec<Vec3> = raw_vertices.into_iter().map(Vec3::normalize).collect();

    let mut triangles: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    // Guarantee every base face has outward counter-clockwise winding.
    for tri in &mut triangles {
        let a = positions[tri[0] as usize];
        let b = positions[tri[1] as usize];
        let c = positions[tri[2] as usize];
        let normal = (b - a).cross(c - a);
        let centroid = a + b + c;
        if normal.dot(centroid) < 0.0 {
            tri.swap(1, 2);
        }
    }

    (positions, triangles)
}

fn get_or_insert_midpoint(
    a: u32,
    b: u32,
    positions: &mut Vec<Vec3>,
    cache: &mut HashMap<(u32, u32), u32>,
) -> u32 {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&idx) = cache.get(&key) {
        return idx;
    }

    let mid = (positions[a as usize] + positions[b as usize]).normalize();
    let idx = positions.len() as u32;
    positions.push(mid);
    cache.insert(key, idx);
    idx
}

/// Builds a 6-slot adjacency list for every vertex, ordered counter-clockwise
/// around each vertex's outward surface normal.
/// Pentagon vertices (degree 5) keep `NO_NEIGHBOR` (`u32::MAX`) in slot 5.
fn build_ordered_neighbors(positions: &[Vec3], triangles: &[[u32; 3]]) -> Vec<[u32; 6]> {
    let n = positions.len();
    let mut adj = vec![[NO_NEIGHBOR; 6]; n];
    let mut counts = vec![0usize; n];

    let mut add_edge = |u: u32, v: u32| {
        let row = &mut adj[u as usize];
        let c = counts[u as usize];
        if !row[..c].contains(&v) {
            debug_assert!(c < 6, "Icosphere vertex degree cannot exceed 6");
            row[c] = v;
            counts[u as usize] = c + 1;
        }
    };

    for &[a, b, c] in triangles {
        add_edge(a, b);
        add_edge(b, a);
        add_edge(b, c);
        add_edge(c, b);
        add_edge(c, a);
        add_edge(a, c);
    }

    // Sort each vertex's neighbors counter-clockwise in its local tangent plane in parallel.
    adj.par_iter_mut().enumerate().for_each(|(i, row)| {
        let deg = counts[i];
        let normal = positions[i];
        let ref_axis = if normal.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let tangent_x = ref_axis.cross(normal).normalize();
        let tangent_y = normal.cross(tangent_x);

        row[..deg].sort_by(|&u, &v| {
            let du = positions[u as usize] - normal;
            let dv = positions[v as usize] - normal;
            let angle_u = du.dot(tangent_y).atan2(du.dot(tangent_x));
            let angle_v = dv.dot(tangent_y).atan2(dv.dot(tangent_x));
            angle_u.total_cmp(&angle_v)
        });
    });

    adj
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::collections::HashSet;

    fn unique_edge_count(triangles: &[[u32; 3]]) -> usize {
        let mut edges = HashSet::with_capacity(triangles.len() * 3 / 2);
        for &[a, b, c] in triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                edges.insert(key);
            }
        }
        edges.len()
    }

    #[test]
    fn euler_characteristic_and_topology_levels_0_2_6() {
        for level in [0u8, 2u8, 6u8] {
            let ico = Icosphere::new(level);
            let v = ico.positions.len();
            let f = ico.triangles.len();
            let e = unique_edge_count(&ico.triangles);

            assert_eq!(v, Icosphere::expected_vertex_count(level));
            assert_eq!(f, Icosphere::expected_triangle_count(level));
            assert_eq!(e, Icosphere::expected_edge_count(level));

            // Euler characteristic for any closed topological sphere: V - E + F = 2
            let euler = v as isize - e as isize + f as isize;
            assert_eq!(euler, 2, "Euler characteristic failed at level {level}");

            // Every vertex must lie on the unit sphere.
            for (idx, p) in ico.positions.iter().enumerate() {
                assert!(
                    (p.length() - 1.0).abs() < 1e-5,
                    "Vertex {idx} not unit length at level {level}: {}",
                    p.length()
                );
            }

            // Every triangle must have outward CCW winding.
            for (idx, &[a, b, c]) in ico.triangles.iter().enumerate() {
                let pa = ico.positions[a as usize];
                let pb = ico.positions[b as usize];
                let pc = ico.positions[c as usize];
                let normal = (pb - pa).cross(pc - pa);
                let centroid = pa + pb + pc;
                assert!(
                    normal.dot(centroid) > 0.0,
                    "Triangle {idx} is wound inward at level {level}"
                );
            }

            // Exactly 12 pentagons (slot 5 == NO_NEIGHBOR) and V - 12 hexagons.
            let mut pentagons = 0usize;
            let mut hexagons = 0usize;
            for (i, nbrs) in ico.neighbors.iter().enumerate() {
                let valid_count = nbrs.iter().filter(|&&n| n != NO_NEIGHBOR).count();
                if valid_count == 5 {
                    assert_eq!(nbrs[5], NO_NEIGHBOR);
                    pentagons += 1;
                } else if valid_count == 6 {
                    hexagons += 1;
                } else {
                    panic!("Vertex {i} has unexpected degree {valid_count} at level {level}");
                }

                // Adjacency must be symmetric.
                for &nbr in nbrs.iter().take(valid_count) {
                    assert!(
                        ico.neighbors[nbr as usize].contains(&(i as u32)),
                        "Asymmetric edge {i} -> {nbr} at level {level}"
                    );
                }
            }
            assert_eq!(pentagons, 12);
            assert_eq!(hexagons, v - 12);
        }
    }

    #[test]
    fn level_6_matches_spec_counts() {
        let ico = Icosphere::new(6);
        assert_eq!(ico.positions.len(), 40_962);
        assert_eq!(ico.triangles.len(), 81_920);
    }

    #[test]
    fn lat_lon_round_trip() {
        let samples = [
            (0.0_f32, 0.0_f32),
            (37.7749, -122.4194),
            (-33.8688, 151.2093),
            (51.5074, -0.1278),
            (89.5, 179.0),
            (-89.5, -179.0),
        ];

        for (lat_deg, lon_deg) in samples {
            let v = lat_lon_to_vec3(lat_deg.to_radians(), lon_deg.to_radians());
            let (lat2, lon2) = vec3_to_lat_lon_deg(v);
            assert!((lat_deg - lat2).abs() < 1e-4, "lat mismatch: {lat_deg} vs {lat2}");
            assert!((lon_deg - lon2).abs() < 1e-4, "lon mismatch: {lon_deg} vs {lon2}");
        }
    }

    #[test]
    fn nearest_vertex_matches_brute_force() {
        let ico = Icosphere::new(4);
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_1234);

        for _ in 0..200 {
            let dir = Vec3::new(
                rng.random_range(-1.0_f32..=1.0),
                rng.random_range(-1.0_f32..=1.0),
                rng.random_range(-1.0_f32..=1.0),
            )
            .normalize_or(Vec3::Y);

            let fast = ico.nearest_vertex(dir);
            let (brute_idx, _) = ico
                .positions
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.dot(dir).total_cmp(&b.dot(dir)))
                .unwrap();

            assert_eq!(fast as usize, brute_idx);
        }
    }
}
