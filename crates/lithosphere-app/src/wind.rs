//! 60 FPS `earth.nullschool.net`-style animated spherical wind particle streamline system.
//!
//! Pre-bakes a fast `128 x 64` equirectangular velocity lookup table from `world.physical.wind`
//! whenever the world updates (~1 ms), then advects ~3,600 spherical particles at O(1) per particle
//! (< 0.4 ms/frame) across 3D Globe, Auto Morph, and all 4 Flat Projections!

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use glam::Vec3;
use lithosphere_core::{World, lat_lon_to_vec3, vec3_to_lat_lon};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const LUT_W: usize = 128;
const LUT_H: usize = 64;

/// Number of simultaneously flowing spherical wind streamlines.
const PARTICLE_COUNT: usize = 4_800;

/// Trail points per streamline (`TRAIL_LEN - 1` ribbon segments per particle).
const TRAIL_LEN: usize = 12;

/// Per-vertex payload for animated wind trail ribbons (`shaders/wind_lines.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct WindTrailVertex {
    pub pos_a: [f32; 3],
    pub pos_b: [f32; 3],
    pub lat_lon_a: [f32; 2],
    pub lat_lon_b: [f32; 2],
    /// `[end_select (0/1), side (-1/+1), alpha_a, alpha_b]`.
    pub params: [f32; 4],
    /// `[speed, 0, 0, 0]`.
    pub meta: [f32; 4],
}

impl WindTrailVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3, // pos_a
            1 => Float32x3, // pos_b
            2 => Float32x2, // lat_lon_a
            3 => Float32x2, // lat_lon_b
            4 => Float32x4, // params
            5 => Float32x4, // meta
        ],
    };
}

/// Fast O(1) bilinear lookup table of spherical tangent wind vectors built from `World`.
struct WindFieldLut {
    vectors: Vec<Vec3>,
}

impl WindFieldLut {
    fn from_world(world: &World) -> Self {
        let mut vectors = vec![Vec3::ZERO; LUT_W * LUT_H];
        if world.physical.wind.is_empty() {
            return Self { vectors };
        }
        for y in 0..LUT_H {
            let lat = -FRAC_PI_2 + ((y as f32 + 0.5) / LUT_H as f32) * PI;
            for x in 0..LUT_W {
                let lon = -PI + ((x as f32 + 0.5) / LUT_W as f32) * TAU;
                let dir = lat_lon_to_vec3(lat, lon);
                let vidx = world.physical.nearest_vertex(dir) as usize;
                vectors[y * LUT_W + x] = world.physical.wind[vidx];
            }
        }
        Self { vectors }
    }

    #[inline]
    fn sample(&self, pos: Vec3) -> Vec3 {
        let (lat, lon) = vec3_to_lat_lon(pos);
        let u = ((lon + PI) / TAU).rem_euclid(1.0) * LUT_W as f32 - 0.5;
        let v = ((lat + FRAC_PI_2) / PI).clamp(0.0, 1.0) * LUT_H as f32 - 0.5;

        let x0 = (u.floor() as i32).rem_euclid(LUT_W as i32) as usize;
        let x1 = (x0 + 1) % LUT_W;
        let y0 = (v.floor() as i32).clamp(0, LUT_H as i32 - 1) as usize;
        let y1 = (y0 + 1).min(LUT_H - 1);

        let tx = u - u.floor();
        let ty = (v - v.floor()).clamp(0.0, 1.0);

        let c00 = self.vectors[y0 * LUT_W + x0];
        let c10 = self.vectors[y0 * LUT_W + x1];
        let c01 = self.vectors[y1 * LUT_W + x0];
        let c11 = self.vectors[y1 * LUT_W + x1];

        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        let raw = a + (b - a) * ty;
        // Keep strictly tangent to the unit sphere.
        raw - pos * raw.dot(pos)
    }
}

struct WindParticle {
    /// Recent positions on the unit sphere (`trail[0]` = head, `trail[TRAIL_LEN - 1]` = tail).
    trail: [Vec3; TRAIL_LEN],
    speed: f32,
    age: f32,
    max_age: f32,
    trail_accum: f32,
}

/// Interactive 60 FPS spherical wind particle streamline simulator.
pub struct WindParticleSystem {
    lut: WindFieldLut,
    particles: Vec<WindParticle>,
    rng_state: u64,
}

impl WindParticleSystem {
    pub fn new(world: &World) -> Self {
        let lut = WindFieldLut::from_world(world);
        let mut sys = Self {
            lut,
            particles: Vec::with_capacity(PARTICLE_COUNT),
            rng_state: world.seed ^ 0x5749_4E44_CAFE_BABE,
        };
        for _ in 0..PARTICLE_COUNT {
            let pos = sys.random_sphere_point();
            let max_age = 1.6 + sys.next_f32() * 2.2;
            let age = sys.next_f32() * max_age;
            let spd = sys.lut.sample(pos).length();
            let trail_accum = sys.next_f32() * 0.035;
            sys.particles.push(WindParticle {
                trail: [pos; TRAIL_LEN],
                speed: spd,
                age,
                max_age,
                trail_accum,
            });
        }
        // Warm up 12 quick steps so trails look lush and flowing on the very first frame!
        for _ in 0..12 {
            sys.step(0.033);
        }
        sys
    }

    /// Refreshes the wind lookup table when the world's climate/terrain changes.
    pub fn rebuild_lut(&mut self, world: &World) {
        self.lut = WindFieldLut::from_world(world);
    }

    /// Advances all wind particles by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.001, 0.05);
        // Angular flow speed in radians/sec per unit wind speed.
        const FLOW_SPEED: f32 = 0.24;
        const TRAIL_STEP_SEC: f32 = 0.028;

        for i in 0..self.particles.len() {
            let p = &mut self.particles[i];
            p.age += dt;
            if p.age >= p.max_age {
                let spawn = random_unit_sphere(&mut self.rng_state);
                p.trail = [spawn; TRAIL_LEN];
                p.age = 0.0;
                p.max_age = 1.6 + next_f32_state(&mut self.rng_state) * 2.2;
                p.speed = self.lut.sample(spawn).length();
                p.trail_accum = 0.0;
                continue;
            }

            let head = p.trail[0];
            let vel = self.lut.sample(head);
            let spd = vel.length();
            if spd < 0.015 {
                p.age = p.max_age; // Respawn stalled particles immediately.
                continue;
            }
            p.speed = p.speed * 0.8 + spd * 0.2;
            let next_head = (head + vel * (FLOW_SPEED * dt)).normalize();

            p.trail_accum += dt;
            if p.trail_accum >= TRAIL_STEP_SEC {
                p.trail_accum -= TRAIL_STEP_SEC;
                for k in (1..TRAIL_LEN).rev() {
                    p.trail[k] = p.trail[k - 1];
                }
            }
            p.trail[0] = next_head;
        }
    }

    /// Builds the current frame's GPU ribbon vertex & index buffers for all active wind trails.
    #[allow(dead_code)]
    pub fn build_gpu_mesh(&self, central_meridian_rad: f32) -> (Vec<WindTrailVertex>, Vec<u32>) {
        let max_segs = self.particles.len() * (TRAIL_LEN - 1);
        let mut vertices = Vec::with_capacity(max_segs * 4);
        let mut indices = Vec::with_capacity(max_segs * 6);
        self.append_gpu_mesh(central_meridian_rad, &mut vertices, &mut indices);
        (vertices, indices)
    }

    /// Appends all active wind trail ribbons into shared GPU vertex/index buffers.
    pub fn append_gpu_mesh(
        &self,
        central_meridian_rad: f32,
        vertices: &mut Vec<WindTrailVertex>,
        indices: &mut Vec<u32>,
    ) {
        for p in &self.particles {
            // Smooth birth fade-in and end-of-life fade-out envelope.
            let life_t = (p.age / p.max_age).clamp(0.0, 1.0);
            let env = (life_t / 0.15).clamp(0.0, 1.0) * ((1.0 - life_t) / 0.22).clamp(0.0, 1.0);
            if env <= 0.01 {
                continue;
            }

            for seg in 0..(TRAIL_LEN - 1) {
                let pa = p.trail[seg];
                let pb = p.trail[seg + 1];
                // Skip degenerate (just-spawned) or antimeridian-wrapping segments.
                if (pa - pb).length_squared() < 1e-9 {
                    continue;
                }
                let (lat_a, lon_a_raw) = vec3_to_lat_lon(pa);
                let (lat_b, lon_b_raw) = vec3_to_lat_lon(pb);
                let lon_a = lithosphere_core::wrap_longitude(lon_a_raw - central_meridian_rad);
                let lon_b = lithosphere_core::wrap_longitude(lon_b_raw - central_meridian_rad);
                if (lon_a - lon_b).abs() > PI * 0.9 {
                    continue;
                }

                // Head (`seg = 0`) is brightest; tail (`seg = TRAIL_LEN - 1`) fades cleanly to 0.
                let t_a = 1.0 - (seg as f32 / (TRAIL_LEN - 1) as f32);
                let t_b = 1.0 - ((seg + 1) as f32 / (TRAIL_LEN - 1) as f32);
                let alpha_a = t_a * t_a * env * 0.92;
                let alpha_b = t_b * t_b * env * 0.92;

                let base = vertices.len() as u32;
                let pa_arr = pa.to_array();
                let pb_arr = pb.to_array();
                let lla = [lat_a, lon_a];
                let llb = [lat_b, lon_b];
                let meta = [p.speed, 0.0, 0.0, 0.0];

                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [0.0, -1.0, alpha_a, alpha_b],
                    meta,
                });
                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [0.0, 1.0, alpha_a, alpha_b],
                    meta,
                });
                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [1.0, 1.0, alpha_a, alpha_b],
                    meta,
                });
                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [1.0, -1.0, alpha_a, alpha_b],
                    meta,
                });

                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }

    fn random_sphere_point(&mut self) -> Vec3 {
        random_unit_sphere(&mut self.rng_state)
    }

    fn next_f32(&mut self) -> f32 {
        next_f32_state(&mut self.rng_state)
    }
}

#[inline]
fn next_f32_state(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / ((1u32 << 24) as f32)
}

#[inline]
fn random_unit_sphere(state: &mut u64) -> Vec3 {
    let z = next_f32_state(state) * 1.94 - 0.97; // Slight polar trim avoids pole clustering
    let lon = next_f32_state(state) * TAU - PI;
    let r = (1.0 - z * z).max(0.0).sqrt();
    Vec3::new(r * lon.sin(), z, r * lon.cos()).normalize()
}

// ============================================================================
// 60 FPS Animated Ocean Current Streamlines (Warm / Cold Thermal Gyres)
// ============================================================================

const CURRENT_PARTICLE_COUNT: usize = 3_600;

struct OceanCurrentLut {
    vectors: Vec<Vec3>,
    thermal_c: Vec<f32>,
    ocean_mask: Vec<f32>,
    ocean_cells: Vec<Vec3>,
}

impl OceanCurrentLut {
    fn from_world(world: &World) -> Self {
        let mut vectors = vec![Vec3::ZERO; LUT_W * LUT_H];
        let mut thermal_c = vec![0.0_f32; LUT_W * LUT_H];
        let mut ocean_mask = vec![0.0_f32; LUT_W * LUT_H];
        let mut ocean_cells = Vec::with_capacity(LUT_W * LUT_H);

        let has_currents = world.climate_diag.ocean_current.len() == world.physical.positions.len();
        let sea_level = world.climate_config.sea_level_offset_m;

        for y in 0..LUT_H {
            let lat = -FRAC_PI_2 + ((y as f32 + 0.5) / LUT_H as f32) * PI;
            for x in 0..LUT_W {
                let lon = -PI + ((x as f32 + 0.5) / LUT_W as f32) * TAU;
                let dir = lat_lon_to_vec3(lat, lon);
                let vidx = world.physical.nearest_vertex(dir) as usize;
                let is_ocean = world.physical.elevation[vidx] <= sea_level;
                let idx = y * LUT_W + x;
                if is_ocean {
                    ocean_mask[idx] = 1.0;
                    let v = if has_currents {
                        world.climate_diag.ocean_current[vidx]
                    } else {
                        Vec3::ZERO
                    };
                    vectors[idx] = v;
                    thermal_c[idx] = world
                        .climate_diag
                        .current_anomaly_c
                        .get(vidx)
                        .copied()
                        .unwrap_or(0.0);
                    if v.length_squared() > 0.0004 {
                        ocean_cells.push(dir);
                    }
                }
            }
        }

        Self {
            vectors,
            thermal_c,
            ocean_mask,
            ocean_cells,
        }
    }

    #[inline]
    fn sample(&self, pos: Vec3) -> (Vec3, f32, f32) {
        let (lat, lon) = vec3_to_lat_lon(pos);
        let u = ((lon + PI) / TAU).rem_euclid(1.0) * LUT_W as f32 - 0.5;
        let v = ((lat + FRAC_PI_2) / PI).clamp(0.0, 1.0) * LUT_H as f32 - 0.5;

        let x0 = (u.floor() as i32).rem_euclid(LUT_W as i32) as usize;
        let x1 = (x0 + 1) % LUT_W;
        let y0 = (v.floor() as i32).clamp(0, LUT_H as i32 - 1) as usize;
        let y1 = (y0 + 1).min(LUT_H - 1);

        let tx = u - u.floor();
        let ty = (v - v.floor()).clamp(0.0, 1.0);

        let i00 = y0 * LUT_W + x0;
        let i10 = y0 * LUT_W + x1;
        let i01 = y1 * LUT_W + x0;
        let i11 = y1 * LUT_W + x1;

        let bilerp_v = |arr: &[Vec3]| {
            let a = arr[i00] + (arr[i10] - arr[i00]) * tx;
            let b = arr[i01] + (arr[i11] - arr[i01]) * tx;
            a + (b - a) * ty
        };
        let bilerp_f = |arr: &[f32]| {
            let a = arr[i00] + (arr[i10] - arr[i00]) * tx;
            let b = arr[i01] + (arr[i11] - arr[i01]) * tx;
            a + (b - a) * ty
        };

        let raw_v = bilerp_v(&self.vectors);
        let tangent_v = raw_v - pos * raw_v.dot(pos);
        let t_c = bilerp_f(&self.thermal_c);
        let mask = bilerp_f(&self.ocean_mask);
        (tangent_v, t_c, mask)
    }

    fn random_ocean_point(&self, rng_state: &mut u64) -> Vec3 {
        if self.ocean_cells.is_empty() {
            return random_unit_sphere(rng_state);
        }
        let idx = ((next_f32_state(rng_state) * self.ocean_cells.len() as f32) as usize)
            .min(self.ocean_cells.len() - 1);
        let base = self.ocean_cells[idx];
        // Small random jitter inside the ocean LUT cell so particles never line up on a grid.
        let jitter = Vec3::new(
            next_f32_state(rng_state) - 0.5,
            next_f32_state(rng_state) - 0.5,
            next_f32_state(rng_state) - 0.5,
        ) * 0.045;
        (base + jitter).normalize()
    }
}

struct CurrentParticle {
    trail: [Vec3; TRAIL_LEN],
    speed: f32,
    thermal_c: f32,
    age: f32,
    max_age: f32,
    trail_accum: f32,
}

/// Interactive 60 FPS spherical ocean current streamline simulator (strictly ocean-only).
pub struct OceanCurrentParticleSystem {
    lut: OceanCurrentLut,
    particles: Vec<CurrentParticle>,
    rng_state: u64,
}

impl OceanCurrentParticleSystem {
    pub fn new(world: &World) -> Self {
        let lut = OceanCurrentLut::from_world(world);
        let mut sys = Self {
            lut,
            particles: Vec::with_capacity(CURRENT_PARTICLE_COUNT),
            rng_state: world.seed ^ 0x4355_5252_454E_5453,
        };
        for _ in 0..CURRENT_PARTICLE_COUNT {
            let pos = sys.lut.random_ocean_point(&mut sys.rng_state);
            let max_age = 2.2 + next_f32_state(&mut sys.rng_state) * 2.8;
            let age = next_f32_state(&mut sys.rng_state) * max_age;
            let (vel, thermal_c, _) = sys.lut.sample(pos);
            let trail_accum = next_f32_state(&mut sys.rng_state) * 0.04;
            sys.particles.push(CurrentParticle {
                trail: [pos; TRAIL_LEN],
                speed: vel.length(),
                thermal_c,
                age,
                max_age,
                trail_accum,
            });
        }
        for _ in 0..14 {
            sys.step(0.033);
        }
        sys
    }

    pub fn rebuild_lut(&mut self, world: &World) {
        self.lut = OceanCurrentLut::from_world(world);
    }

    pub fn step(&mut self, dt: f32) {
        if self.lut.ocean_cells.is_empty() {
            return;
        }
        let dt = dt.clamp(0.001, 0.05);
        // Ocean currents glide gracefully slower than atmospheric jet streams.
        const FLOW_SPEED: f32 = 0.145;
        const TRAIL_STEP_SEC: f32 = 0.036;

        for p in &mut self.particles {
            p.age += dt;
            if p.age >= p.max_age {
                let spawn = self.lut.random_ocean_point(&mut self.rng_state);
                let (vel, thermal_c, _) = self.lut.sample(spawn);
                p.trail = [spawn; TRAIL_LEN];
                p.age = 0.0;
                p.max_age = 2.2 + next_f32_state(&mut self.rng_state) * 2.8;
                p.speed = vel.length();
                p.thermal_c = thermal_c;
                p.trail_accum = 0.0;
                continue;
            }

            let head = p.trail[0];
            let (vel, thermal_c, ocean_mask) = self.lut.sample(head);
            let spd = vel.length();
            if ocean_mask < 0.45 || spd < 0.012 {
                p.age = p.max_age;
                continue;
            }

            p.speed = p.speed * 0.82 + spd * 0.18;
            p.thermal_c = p.thermal_c * 0.85 + thermal_c * 0.15;
            let next_head = (head + vel * (FLOW_SPEED * dt)).normalize();

            p.trail_accum += dt;
            if p.trail_accum >= TRAIL_STEP_SEC {
                p.trail_accum -= TRAIL_STEP_SEC;
                for k in (1..TRAIL_LEN).rev() {
                    p.trail[k] = p.trail[k - 1];
                }
            }
            p.trail[0] = next_head;
        }
    }

    pub fn append_gpu_mesh(
        &self,
        central_meridian_rad: f32,
        vertices: &mut Vec<WindTrailVertex>,
        indices: &mut Vec<u32>,
    ) {
        if self.lut.ocean_cells.is_empty() {
            return;
        }
        for p in &self.particles {
            let life_t = (p.age / p.max_age).clamp(0.0, 1.0);
            let env = (life_t / 0.16).clamp(0.0, 1.0) * ((1.0 - life_t) / 0.24).clamp(0.0, 1.0);
            if env <= 0.01 {
                continue;
            }

            for seg in 0..(TRAIL_LEN - 1) {
                let pa = p.trail[seg];
                let pb = p.trail[seg + 1];
                if (pa - pb).length_squared() < 1e-9 {
                    continue;
                }
                let (lat_a, lon_a_raw) = vec3_to_lat_lon(pa);
                let (lat_b, lon_b_raw) = vec3_to_lat_lon(pb);
                let lon_a = lithosphere_core::wrap_longitude(lon_a_raw - central_meridian_rad);
                let lon_b = lithosphere_core::wrap_longitude(lon_b_raw - central_meridian_rad);
                if (lon_a - lon_b).abs() > PI * 0.9 {
                    continue;
                }

                let t_a = 1.0 - (seg as f32 / (TRAIL_LEN - 1) as f32);
                let t_b = 1.0 - ((seg + 1) as f32 / (TRAIL_LEN - 1) as f32);
                let alpha_a = t_a * t_a * env * 0.95;
                let alpha_b = t_b * t_b * env * 0.95;

                let base = vertices.len() as u32;
                let pa_arr = pa.to_array();
                let pb_arr = pb.to_array();
                let lla = [lat_a, lon_a];
                let llb = [lat_b, lon_b];
                // meta: [speed, kind (1.0 = ocean current), thermal_anomaly_c, 0.0]
                let meta = [p.speed, 1.0, p.thermal_c, 0.0];

                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [0.0, -1.0, alpha_a, alpha_b],
                    meta,
                });
                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [0.0, 1.0, alpha_a, alpha_b],
                    meta,
                });
                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [1.0, 1.0, alpha_a, alpha_b],
                    meta,
                });
                vertices.push(WindTrailVertex {
                    pos_a: pa_arr,
                    pos_b: pb_arr,
                    lat_lon_a: lla,
                    lat_lon_b: llb,
                    params: [1.0, -1.0, alpha_a, alpha_b],
                    meta,
                });

                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
}
