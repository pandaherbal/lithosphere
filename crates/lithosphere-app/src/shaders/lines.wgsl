// ============================================================================
// Lithosphere — Phase 4 Screen-Space Vector Line Shader (WGSL)
// ============================================================================
// Expands river (and Phase 6 border) polyline segments into camera-facing
// screen-space quads so line widths stay razor-sharp and scale smoothly by
// `sqrt(flux)` in screen pixels at EVERY zoom level, using the exact same
// 3D Globe <-> Auto Morph <-> 4 Flat Projections transform as `planet.wgsl`.
// ============================================================================

const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;
const QUARTER_PI: f32 = 0.78539816339;
const MAX_MERCATOR_LAT: f32 = 1.4844222;
const ROBINSON_Y_SCALE: f32 = 1.5933781;

const ROBINSON_PLEN: array<f32, 19> = array<f32, 19>(
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962,
    0.8679, 0.8350, 0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
);

const ROBINSON_PDFE: array<f32, 19> = array<f32, 19>(
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571,
    0.6176, 0.6769, 0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
);

// Shared uniform buffer layout matching `PlanetUniforms` in renderer.rs (240 bytes).
struct PlanetUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_zoom: vec4<f32>,
    hover_pos_active: vec4<f32>,
    flags: vec4<f32>,
    morph_center_dir_scale: vec4<f32>,
    morph_east_merc_x: vec4<f32>,
    morph_north_merc_y: vec4<f32>,
    flat_camera: vec4<f32>,
    proj_params: vec4<f32>,
    visual_params: vec4<f32>,
    // x = brush_radius_rad, y = scientific_overlay_id, z = viewport_w_px, w = viewport_h_px
    brush_viewport: vec4<f32>,
    // x = seed_ox, y = seed_oy, z = seed_oz, w = mesh_level
    seed_params: vec4<f32>,
    // x = central_meridian_rad, yzw = reserved
    frame_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: PlanetUniforms;

struct LineVertexInput {
    @location(0) pos_a: vec3<f32>,
    @location(1) pos_b: vec3<f32>,
    @location(2) lat_lon_a: vec2<f32>,
    @location(3) lat_lon_b: vec2<f32>,
    // x = end_select (0.0 = A, 1.0 = B), y = side (-1.0 or +1.0),
    // z = radius_a_px, w = radius_b_px.
    @location(4) params: vec4<f32>,
    // x = flux_a, y = flux_b, z = stream_order, w = branch_max_flux.
    @location(5) flow_meta: vec4<f32>,
    // x = raw_elev_a, y = raw_elev_b, z = base_lake_sdf_a, w = base_lake_sdf_b.
    @location(6) elev_lake_ab: vec4<f32>,
    // x = slope_e_a, y = slope_n_a, z = slope_e_b, w = slope_n_b.
    @location(7) slope_ab: vec4<f32>,
    // x = rain_a, y = temp_a, z = rain_b, w = temp_b.
    @location(8) climate_ab: vec4<f32>,
};

struct LineVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    // Local pixel coordinates in the segment's capsule frame: x along A->B, y perpendicular.
    @location(0) local_xy: vec2<f32>,
    // (seg_len_px, radius_a_px, radius_b_px).
    @location(1) seg_radii: vec3<f32>,
    // (flux_a, flux_b, stream_order, branch_max_flux).
    @location(2) flow_info: vec4<f32>,
    @location(3) ndotv: f32,
    @location(4) sphere_pos: vec3<f32>,
    @location(5) elev_lake_ab: vec4<f32>,
    @location(6) slope_ab: vec4<f32>,
    @location(7) climate_ab: vec4<f32>,
};

fn project_mercator(lat: f32, lon: f32) -> vec2<f32> {
    let clamped_lat = clamp(lat, -MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    let y = log(tan(QUARTER_PI + 0.5 * clamped_lat));
    return vec2<f32>(lon, y);
}

fn project_equirectangular(lat: f32, lon: f32) -> vec2<f32> {
    return vec2<f32>(lon, clamp(lat, -HALF_PI, HALF_PI));
}

fn project_robinson(lat: f32, lon: f32) -> vec2<f32> {
    let abs_lat_deg = clamp(abs(lat) * (180.0 / PI), 0.0, 90.0);
    let scaled = abs_lat_deg / 5.0;
    let idx = min(u32(floor(scaled)), 17u);
    let frac = clamp(scaled - f32(idx), 0.0, 1.0);
    let plen = mix(ROBINSON_PLEN[idx], ROBINSON_PLEN[idx + 1u], frac);
    let pdfe = mix(ROBINSON_PDFE[idx], ROBINSON_PDFE[idx + 1u], frac);
    let sign_lat = select(-1.0, 1.0, lat >= 0.0);
    return vec2<f32>(plen * lon, sign_lat * ROBINSON_Y_SCALE * pdfe);
}

fn project_mollweide(lat: f32, lon: f32) -> vec2<f32> {
    let clamped_lat = clamp(lat, -HALF_PI, HALF_PI);
    var theta = clamped_lat;
    if (abs(clamped_lat) >= HALF_PI - 1e-5) {
        theta = select(-HALF_PI, HALF_PI, clamped_lat >= 0.0);
    } else {
        let rhs = PI * sin(clamped_lat);
        for (var i = 0; i < 7; i = i + 1) {
            let two_t = 2.0 * theta;
            let f_val = two_t + sin(two_t) - rhs;
            let df_val = 2.0 + 2.0 * cos(two_t);
            if (abs(df_val) < 1e-6) {
                break;
            }
            theta = clamp(theta - f_val / df_val, -HALF_PI, HALF_PI);
        }
    }
    return vec2<f32>(lon * cos(theta), HALF_PI * sin(theta));
}

fn project_equal_earth(lat: f32, lon: f32) -> vec2<f32> {
    let clamped_lat = clamp(lat, -HALF_PI, HALF_PI);
    let theta = asin(clamp(0.8660254 * sin(clamped_lat), -1.0, 1.0));
    let t2 = theta * theta;
    let t6 = t2 * t2 * t2;
    let t8 = t6 * t2;
    let denom = 1.340264 + 3.0 * -0.081106 * t2 + 7.0 * 0.000893 * t6 + 9.0 * 0.003796 * t8;
    let norm = 1.1607026;
    let x = norm * (2.0 * 1.7320508 * lon * cos(theta)) / (3.0 * denom);
    let y = norm * theta * (1.340264 - 0.081106 * t2 + 0.000893 * t6 + 0.003796 * t8);
    return vec2<f32>(x, y);
}

fn project_winkel_tripel(lat: f32, lon: f32) -> vec2<f32> {
    let clamped_lat = clamp(lat, -HALF_PI, HALF_PI);
    let alpha = acos(clamp(cos(clamped_lat) * cos(0.5 * lon), -1.0, 1.0));
    let sinc = select(sin(alpha) / alpha, 1.0, alpha < 1e-5);
    let norm = 1.2220302;
    let x = norm * 0.5 * (lon * (2.0 / PI) + (2.0 * cos(clamped_lat) * sin(0.5 * lon)) / sinc);
    let y = norm * 0.5 * (clamped_lat + sin(clamped_lat) / sinc);
    return vec2<f32>(x, y);
}

fn project_flat(lat: f32, lon: f32, proj_id: u32) -> vec2<f32> {
    switch proj_id {
        case 1u: { return project_equirectangular(lat, lon); }
        case 2u: { return project_robinson(lat, lon); }
        case 3u: { return project_mollweide(lat, lon); }
        case 4u: { return project_equal_earth(lat, lon); }
        case 5u: { return project_winkel_tripel(lat, lon); }
        default: { return project_mercator(lat, lon); }
    }
}

// Applies the exact same projection + slight elevation bias toward the camera as `planet.wgsl`
// so rivers hug terrain cleanly with zero Z-fighting against the Depth32Float buffer.
fn project_river_point(pos: vec3<f32>, lat_lon: vec2<f32>) -> vec4<f32> {
    let locked_flat = u.proj_params.x > 0.5;
    if (locked_flat) {
        let proj_id = u32(u.proj_params.y + 0.5);
        let flat_xy = project_flat(lat_lon.x, lat_lon.y, proj_id);
        let ndc_x = (flat_xy.x - u.flat_camera.x) / u.flat_camera.z;
        let ndc_y = (flat_xy.y - u.flat_camera.y) / u.flat_camera.w;
        // Slightly closer Z (0.495 < 0.5) than the flat planet plane so rivers draw cleanly on top.
        return vec4<f32>(ndc_x, ndc_y, 0.495, 1.0);
    }

    let morph_t = u.flags.w;
    // Slight outward radial lift prevents Z-fighting on the 3D sphere.
    let lift = 1.0018;
    var world_pos = pos * lift;
    if (morph_t > 0.0001) {
        let p_merc = project_mercator(lat_lon.x, lat_lon.y + u.frame_params.x);
        let raw_dlon = p_merc.x - u.morph_east_merc_x.w;
        let wrapped_dlon = raw_dlon - (2.0 * PI) * round(raw_dlon / (2.0 * PI));
        let merc_scale = u.morph_center_dir_scale.w;
        let dx = wrapped_dlon * merc_scale;
        let dy = (p_merc.y - u.morph_north_merc_y.w) * merc_scale;
        let p_tangent = u.morph_center_dir_scale.xyz * lift
            + u.morph_east_merc_x.xyz * dx
            + u.morph_north_merc_y.xyz * dy;
        world_pos = mix(pos * lift, p_tangent, morph_t);
    }

    return u.view_proj * vec4<f32>(world_pos, 1.0);
}

@vertex
fn vs_main(in: LineVertexInput) -> LineVertexOutput {
    var out: LineVertexOutput;
    let clip_a = project_river_point(in.pos_a, in.lat_lon_a);
    let clip_b = project_river_point(in.pos_b, in.lat_lon_b);

    let end_t = in.params.x;
    let side = in.params.y;
    let locked_flat = u.proj_params.x > 0.5;
    let morph_t = u.flags.w;

    // Compute screen-space segment vector in real pixels.
    let vp = max(u.brush_viewport.zw, vec2<f32>(1.0, 1.0));
    let ndc_a = clip_a.xy / max(clip_a.w, 1e-4);
    let ndc_b = clip_b.xy / max(clip_b.w, 1e-4);
    let screen_delta = (ndc_b - ndc_a) * vp * 0.5;
    let seg_len_px = length(screen_delta);

    // Guard against behind-camera vertices or antipodal wrap-around streaks during Auto morph.
    let wrap_jump = (!locked_flat && morph_t > 0.001 && seg_len_px > min(vp.x, vp.y) * 0.22);
    if (clip_a.w <= 0.001 || clip_b.w <= 0.001 || wrap_jump) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_xy = vec2<f32>(0.0, 0.0);
        out.seg_radii = vec3<f32>(1.0, 0.5, 0.5);
        out.flow_info = vec4<f32>(0.0, 0.0, 1.0, 0.0);
        out.ndotv = -1.0;
        out.sphere_pos = vec3<f32>(0.0, 1.0, 0.0);
        out.elev_lake_ab = vec4<f32>(-1000.0, -1000.0, 0.0, 0.0);
        out.slope_ab = vec4<f32>(0.0);
        out.climate_ab = vec4<f32>(0.0);
        return out;
    }

    let pos_cur = normalize(mix(in.pos_a, in.pos_b, end_t));
    let view_dir = normalize(u.camera_pos_zoom.xyz - pos_cur);
    out.ndotv = select(clamp(dot(pos_cur, view_dir), -1.0, 1.0), 1.0, locked_flat || morph_t > 0.85);

    let dir = select(vec2<f32>(1.0, 0.0), screen_delta / seg_len_px, seg_len_px > 1e-4);
    let perp = vec2<f32>(-dir.y, dir.x);

    // Zoom-responsive hairline scaling:
    // - Zoomed out (globe overview): whisper-thin delicate threads (~0.5..0.9 px).
    // - Zoomed in (regional/detail): crisp ~1.0 px tributaries tapering up to ~2.2 px mainstems.
    let zoom = u.camera_pos_zoom.w;
    let zoom_scale = mix(0.42, 1.10, smoothstep(0.8, 5.5, zoom));
    let r_a = clamp(in.params.z * zoom_scale, 0.16, 1.05);
    let r_b = clamp(in.params.w * zoom_scale, 0.16, 1.05);
    let aa_pad = 0.85;
    let r_max = max(r_a, r_b) + aa_pad;

    // Extend quad past both A and B by `r_max` so round end-caps form seamless miter-free joins!
    let along_ext = select(-r_max, r_max, end_t > 0.5);
    let local_x = end_t * seg_len_px + along_ext;
    let local_y = side * r_max;

    let offset_px = dir * along_ext + perp * local_y;
    let offset_ndc = (offset_px * 2.0) / vp;
    let clip_cur = mix(clip_a, clip_b, end_t);
    var final_clip = clip_cur;
    final_clip.x += offset_ndc.x * clip_cur.w;
    final_clip.y += offset_ndc.y * clip_cur.w;

    out.clip_position = final_clip;
    out.local_xy = vec2<f32>(local_x, local_y);
    out.seg_radii = vec3<f32>(seg_len_px, r_a, r_b);
    // Carry `(flux_a, flux_b, stream_order, branch_max_flux)` so major mainstems stay visible
    // as sleek hairlines even when zoomed out, while order-1 tributaries wait until zoomed in!
    out.flow_info = in.flow_meta;
    out.sphere_pos = pos_cur;
    out.elev_lake_ab = in.elev_lake_ab;
    out.slope_ab = in.slope_ab;
    out.climate_ab = in.climate_ab;
    return out;
}

fn srgb(r: f32, g: f32, b: f32) -> vec3<f32> {
    return pow(vec3<f32>(r, g, b), vec3<f32>(2.2));
}

// Exact coastline, fjord, and lake fractal parity helpers matching `planet.wgsl` bit-for-bit
// so rivers clip pixel-perfectly against fractal bays, fjords, lakes, and live Sea Level Offset!
fn river_hash3(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

fn river_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let n000 = river_hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = river_hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = river_hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = river_hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = river_hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = river_hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = river_hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = river_hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * 2.0 - 1.0;
}

fn river_fbm3(p: vec3<f32>) -> f32 {
    let a = river_noise3(p);
    let b = river_noise3(p * 2.13 + vec3<f32>(7.1, 13.7, 5.3));
    let c = river_noise3(p * 4.41 + vec3<f32>(19.3, 3.9, 11.7));
    return a * 0.55 + b * 0.30 + c * 0.15;
}

fn river_stretch(p: vec3<f32>, dir: vec3<f32>, squash: f32) -> vec3<f32> {
    return p - dir * (dot(p, dir) * squash);
}

fn river_eff_dry_sdf(
    n: vec3<f32>,
    raw_elev: f32,
    base_lake_sdf: f32,
    slope_en: vec2<f32>,
    rain_mm: f32,
    temp_c: f32,
    seed_off: vec3<f32>,
    fine_lod: f32,
) -> f32 {
    let slope_norm = length(slope_en) / 42000.0;
    let abs_lat = abs(asin(clamp(n.y, -1.0, 1.0)) * (180.0 / PI));

    // 1. Universal fractal coastline delta (mirrors `universal_coast_delta_m` in `planet.wgsl`)
    var coast_delta = 0.0;
    let c_band = smoothstep(-780.0, -90.0, raw_elev) * (1.0 - smoothstep(140.0, 780.0, raw_elev));
    if (c_band > 0.001) {
        let cw = vec3<f32>(
            river_noise3(n * 22.0 + seed_off + vec3<f32>(2.7, 8.1, 4.3)),
            river_noise3(n * 22.0 + seed_off + vec3<f32>(9.3, 1.7, 6.9)),
            river_noise3(n * 22.0 + seed_off + vec3<f32>(5.1, 12.4, 1.9)),
        );
        let cq = n + cw * 0.015;
        let f_macro = river_fbm3(cq * 36.0 + seed_off * 0.6);
        let f_micro = river_fbm3(cq * 88.0 + seed_off * 1.2 + vec3<f32>(13.1, 4.7, 9.2)) * fine_lod;
        coast_delta = (f_macro * 0.68 + f_micro * 0.32) * (135.0 + 380.0 * clamp(slope_norm, 0.0, 1.35)) * c_band;
    }

    // 2. Glacial fjord delta (mirrors `glacial_fjord_delta_m` in `planet.wgsl`)
    var fjord_delta = 0.0;
    let f_lat = smoothstep(48.0, 62.0, abs_lat);
    let f_band = smoothstep(-440.0, -75.0, raw_elev) * (1.0 - smoothstep(260.0, 740.0, raw_elev));
    if (f_lat > 0.001 && f_band > 0.001) {
        let region = smoothstep(-0.20, 0.42, river_fbm3(n * 4.8 + seed_off));
        let mountain_coast = 0.30 + 0.70 * smoothstep(0.05, 0.32, slope_norm);
        let strength = f_lat * f_band * region * mountain_coast;
        if (strength > 0.002) {
            let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.98);
            let east = normalize(cross(up_ref, n));
            let north = normalize(cross(n, east));
            let s_len = length(slope_en);
            let s_dir = select(vec2<f32>(1.0, 0.0), slope_en / s_len, s_len > 1e-3);
            let inland_dir = normalize(east * s_dir.x + north * s_dir.y);
            let coast_dir = normalize(cross(n, inland_dir));
            let wm = vec3<f32>(
                river_fbm3(n * 38.0 + seed_off),
                river_fbm3(n * 38.0 + seed_off + vec3<f32>(11.3, 5.7, 2.9)),
                river_fbm3(n * 38.0 + seed_off + vec3<f32>(4.1, 13.9, 8.3)),
            );
            let wr = vec3<f32>(
                river_noise3(n * 115.0 + seed_off * 1.4),
                river_noise3(n * 115.0 + seed_off * 1.4 + vec3<f32>(7.7, 3.1, 12.5)),
                river_noise3(n * 115.0 + seed_off * 1.4 + vec3<f32>(15.2, 9.4, 2.1)),
            );
            let q = n + wm * 0.0068 + wr * (0.0020 * fine_lod);
            let t_main = smoothstep(0.05, -0.44, river_fbm3(river_stretch(q, inland_dir, 0.78) * 52.0 + seed_off * 0.7));
            let b1_dir = normalize(inland_dir * 0.788 + coast_dir * 0.616);
            let b2_dir = normalize(inland_dir * 0.788 - coast_dir * 0.616);
            let t_b1 = smoothstep(-0.04, -0.48, river_fbm3(river_stretch(q, b1_dir, 0.75) * 74.0 + seed_off * 1.1 + vec3<f32>(7.1, 2.3, 9.7)));
            let t_b2 = smoothstep(-0.04, -0.48, river_fbm3(river_stretch(q, b2_dir, 0.75) * 74.0 + seed_off * 1.3 + vec3<f32>(14.3, 8.9, 3.1)));
            let branch = max(t_b1, t_b2) * (0.48 + 0.52 * fine_lod);
            let rjag = river_fbm3(q * 138.0 + seed_off * 1.6) * 0.58 + river_noise3(q * 260.0 + seed_off * 2.2) * 0.42 * fine_lod;
            let fcut = clamp(t_main + branch * 0.65 + rjag * 0.14 * max(t_main, branch), 0.0, 1.25);
            let off_m = smoothstep(-290.0, -30.0, raw_elev) * (1.0 - smoothstep(12.0, 95.0, raw_elev));
            let sk = smoothstep(0.16, 0.52, river_fbm3(q * 88.0 + seed_off * 1.2) + 0.40 * river_noise3(q * 195.0 + seed_off * 1.9) * fine_lod) * off_m;
            fjord_delta = (sk * 255.0 * (1.0 - t_main * 0.88) - fcut * 490.0) * strength;
        }
    }

    let eff_elev = raw_elev + coast_delta + fjord_delta;

    // 3. Highland lake fractal shoreline delta
    var mesh_lake_sdf = base_lake_sdf;
    let l_band = 1.0 - smoothstep(45.0, 260.0, abs(base_lake_sdf));
    if (l_band > 0.001) {
        let lw = vec3<f32>(
            river_noise3(n * 28.0 + seed_off + vec3<f32>(6.3, 1.9, 10.4)),
            river_noise3(n * 28.0 + seed_off + vec3<f32>(12.1, 7.4, 3.2)),
            river_noise3(n * 28.0 + seed_off + vec3<f32>(3.8, 14.5, 8.7)),
        );
        let lq = n + lw * 0.013;
        let wave = river_fbm3(lq * 48.0 + seed_off * 0.85) * 0.68
            + river_noise3(lq * 112.0 + seed_off * 1.4) * 0.32 * fine_lod;
        mesh_lake_sdf += wave * 95.0 * l_band;
    }

    // 4. Procedural Finnish / Canadian Shield glacial-scour lakelands (exact parity with `planet.wgsl`)
    var lakeland_sdf = -500.0;
    let shield_lat = smoothstep(46.0, 56.0, abs_lat) * (1.0 - smoothstep(70.0, 77.0, abs_lat));
    let shield_elev = smoothstep(22.0, 80.0, eff_elev) * (1.0 - smoothstep(320.0, 680.0, eff_elev));
    let shield_flat = 1.0 - smoothstep(0.14, 0.34, slope_norm);
    let shield_wet = smoothstep(260.0, 480.0, rain_mm) * smoothstep(-8.0, -1.0, temp_c);
    let phys_ok = min(min(shield_lat, shield_elev), min(shield_flat, shield_wet));
    if (phys_ok > 0.005) {
        let reg_mask = smoothstep(-0.18, 0.26, river_fbm3(n * 6.2 + seed_off + vec3<f32>(21.7, 8.3, 14.9)));
        let lake_zone = phys_ok * reg_mask;
        if (lake_zone > 0.005) {
            let sheared = vec3<f32>(
                n.x * 1.75 + n.z * 0.55,
                n.y * 1.15,
                n.z * 0.78 - n.x * 0.55,
            );
            let lw2 = vec3<f32>(
                river_noise3(n * 42.0 + seed_off + vec3<f32>(3.1, 9.7, 15.2)),
                river_noise3(n * 42.0 + seed_off + vec3<f32>(14.3, 2.1, 7.8)),
                river_noise3(n * 42.0 + seed_off + vec3<f32>(6.9, 17.4, 4.3)),
            );
            let ql = sheared + lw2 * 0.013;
            let med_val = river_fbm3(ql * 36.0 + seed_off * 0.8);
            let med_sdf = (med_val - mix(0.95, 0.41, lake_zone)) * 320.0;
            let fine_val = river_noise3(ql * 84.0 + seed_off * 1.4) * 0.70
                + river_noise3(ql * 168.0 + seed_off * 2.1) * 0.30 * fine_lod;
            let fine_sdf = (fine_val - mix(0.95, 0.44, lake_zone)) * 240.0;
            lakeland_sdf = max(med_sdf, fine_sdf);
        }
    }

    let lake_sdf = max(mesh_lake_sdf, lakeland_sdf);
    return min(eff_elev, -lake_sdf);
}

@fragment
fn fs_main(in: LineVertexOutput) -> @location(0) vec4<f32> {
    // Discard far-side globe rivers cleanly (belt-and-suspenders alongside Depth32Float).
    if (in.ndotv < 0.02) {
        discard;
    }

    // Exact 2D screen-space capsule signed distance for seamless round joins & tapered strokes.
    let seg_len = max(in.seg_radii.x, 1e-4);
    let t = clamp(in.local_xy.x / seg_len, 0.0, 1.0);

    // Clip river fragments strictly to dry land against exact fractal coastlines, fjords, lakes,
    // AND live `u.visual_params.y` (Sea Level Offset) so rivers never extend into water!
    let n = normalize(in.sphere_pos);
    let raw_elev = mix(in.elev_lake_ab.x, in.elev_lake_ab.y, t) - u.visual_params.y;
    let base_lake_sdf = mix(in.elev_lake_ab.z, in.elev_lake_ab.w, t);
    let slope_en = mix(in.slope_ab.xy, in.slope_ab.zw, t);
    let rain_mm = mix(in.climate_ab.x, in.climate_ab.z, t);
    let temp_c = mix(in.climate_ab.y, in.climate_ab.w, t);
    let fine_lod = 0.45 + 0.55 * smoothstep(1.0, 3.5, u.camera_pos_zoom.w);
    let dry_sdf = river_eff_dry_sdf(
        n,
        raw_elev,
        base_lake_sdf,
        slope_en,
        rain_mm,
        temp_c,
        u.seed_params.xyz,
        fine_lod,
    );
    if (dry_sdf <= 1.5) {
        discard;
    }
    let closest = vec2<f32>(t * seg_len, 0.0);
    let dist_px = length(in.local_xy - closest);
    let radius_px = mix(in.seg_radii.y, in.seg_radii.z, t);
    let flux = mix(in.flow_info.x, in.flow_info.y, t);
    let stream_order = in.flow_info.z;
    let branch_max = in.flow_info.w;
    let lod_flux = max(flux, branch_max * 0.55);

    // Classic atlas two-tier zoom LOD:
    // - Zoomed out (globe / world view): major mainstems (`order >= 2`, high discharge) show as
    //   delicate hairline rivers, while order-1 tributaries stay completely hidden.
    // - Zoomed in (~3.0x..5.0x): tributaries emerge smoothly to reveal full dendritic networks.
    let zoom = u.camera_pos_zoom.w;
    let is_tributary = stream_order < 1.5;
    var lod_alpha = 0.0;
    if (is_tributary) {
        let trib_reveal = smoothstep(2.9, 4.0, zoom);
        let trib_min_flux = mix(9500.0, 550.0, smoothstep(3.0, 5.0, zoom));
        lod_alpha = trib_reveal * smoothstep(trib_min_flux * 0.55, trib_min_flux * 1.15, lod_flux);
    } else {
        let trunk_min_flux = mix(16500.0, 2600.0, smoothstep(0.9, 3.8, zoom));
        lod_alpha = smoothstep(trunk_min_flux * 0.65, trunk_min_flux * 1.15, branch_max);
    }
    if (lod_alpha < 0.02) {
        discard;
    }

    // Tight subpixel anti-aliased capsule rim (`±0.42 px`) with sub-pixel optical thinning so
    // zoomed-out globe rivers read as ultra-fine cartographic threads instead of thick bars.
    let aa_half = 0.42;
    let edge_alpha = 1.0 - smoothstep(max(radius_px - aa_half, 0.0), radius_px + aa_half, dist_px);
    let thin_alpha = clamp(radius_px / 0.42, 0.48, 1.0);
    let alpha = edge_alpha * thin_alpha * lod_alpha;
    if (alpha < 0.02) {
        discard;
    }

    let visual_mode = u32(u.visual_params.x + 0.5);
    var color = srgb(0.20, 0.49, 0.76); // Default Topographic Atlas cobalt river
    if (visual_mode == 0u) {
        color = srgb(0.55, 0.78, 0.87); // Google Maps crisp light-blue river
    } else if (visual_mode == 2u) {
        color = srgb(0.14, 0.39, 0.62); // Satellite natural deep river blue
    } else if (visual_mode == 3u) {
        color = srgb(0.10, 0.30, 0.54); // Scientific crisp river trace
    }

    if (u.visual_params.w < 0.5) {
        color = pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    }

    return vec4<f32>(color, alpha);
}
