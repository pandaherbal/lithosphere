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

fn project_flat(lat: f32, lon: f32, proj_id: u32) -> vec2<f32> {
    switch proj_id {
        case 1u: { return project_equirectangular(lat, lon); }
        case 2u: { return project_robinson(lat, lon); }
        case 3u: { return project_mollweide(lat, lon); }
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
    return out;
}

fn srgb(r: f32, g: f32, b: f32) -> vec3<f32> {
    return pow(vec3<f32>(r, g, b), vec3<f32>(2.2));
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
