// ============================================================================
// Lithosphere — Animated Spherical Wind Streamline Shader (WGSL)
// ============================================================================
// Renders glowing `earth.nullschool.net`-style speed-colored wind trails across
// 3D Globe, Auto Morph, and all 4 Flat Projections using shared `PlanetUniforms`.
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
    brush_viewport: vec4<f32>,
    seed_params: vec4<f32>,
    frame_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: PlanetUniforms;

struct WindVertexInput {
    @location(0) pos_a: vec3<f32>,
    @location(1) pos_b: vec3<f32>,
    @location(2) lat_lon_a: vec2<f32>,
    @location(3) lat_lon_b: vec2<f32>,
    // x = end_select (0/1), y = side (-1/+1), z = alpha_a, w = alpha_b
    @location(4) params: vec4<f32>,
    // x = speed, y = kind (0 = wind, 1 = ocean current), z = thermal_anomaly_c
    @location(5) wind_meta: vec4<f32>,
};

struct WindVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) alpha: f32,
    @location(1) speed: f32,
    @location(2) across: f32,
    @location(3) ndotv: f32,
    @location(4) kind: f32,
    @location(5) thermal_c: f32,
};

fn project_mercator(lat: f32, lon: f32) -> vec2<f32> {
    let clamped_lat = clamp(lat, -MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    return vec2<f32>(lon, log(tan(QUARTER_PI + 0.5 * clamped_lat)));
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

fn project_wind_point(pos: vec3<f32>, lat_lon: vec2<f32>) -> vec4<f32> {
    let locked_flat = u.proj_params.x > 0.5;
    if (locked_flat) {
        let proj_id = u32(u.proj_params.y + 0.5);
        let flat_xy = project_flat(lat_lon.x, lat_lon.y, proj_id);
        let ndc_x = (flat_xy.x - u.flat_camera.x) / u.flat_camera.z;
        let ndc_y = (flat_xy.y - u.flat_camera.y) / u.flat_camera.w;
        return vec4<f32>(ndc_x, ndc_y, 0.492, 1.0);
    }

    let morph_t = u.flags.w;
    let lift = 1.0032;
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
fn vs_main(in: WindVertexInput) -> WindVertexOutput {
    var out: WindVertexOutput;
    let clip_a = project_wind_point(in.pos_a, in.lat_lon_a);
    let clip_b = project_wind_point(in.pos_b, in.lat_lon_b);

    let end_t = in.params.x;
    let side = in.params.y;
    let vp = max(u.brush_viewport.zw, vec2<f32>(1.0, 1.0));

    let ndc_a = clip_a.xy / max(abs(clip_a.w), 1e-5);
    let ndc_b = clip_b.xy / max(abs(clip_b.w), 1e-5);
    let diff_px = (ndc_b - ndc_a) * 0.5 * vp;
    let seg_len = length(diff_px);

    // Cull antimeridian/wrap-stretched ribbons cleanly.
    if (seg_len < 0.05 || seg_len > vp.x * 0.25) {
        out.clip_position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.alpha = 0.0;
        out.speed = 0.0;
        out.across = 0.0;
        out.ndotv = 0.0;
        out.kind = 0.0;
        out.thermal_c = 0.0;
        return out;
    }

    let dir = diff_px / seg_len;
    let perp = vec2<f32>(-dir.y, dir.x);
    let is_current = in.wind_meta.y > 0.5;
    let half_w_px = select(
        mix(1.05, 1.65, clamp(in.wind_meta.x / 1.2, 0.0, 1.0)),
        mix(1.35, 2.25, clamp(in.wind_meta.x / 1.0, 0.0, 1.0)),
        is_current,
    );

    let base_clip = select(clip_a, clip_b, end_t > 0.5);
    let offset_ndc = (perp * (side * half_w_px)) * (2.0 / vp);
    out.clip_position = vec4<f32>(
        base_clip.xy + offset_ndc * base_clip.w,
        base_clip.z,
        base_clip.w,
    );
    out.alpha = select(in.params.z, in.params.w, end_t > 0.5);
    out.speed = in.wind_meta.x;
    out.across = side;
    out.kind = in.wind_meta.y;
    out.thermal_c = in.wind_meta.z;

    let locked_flat = u.proj_params.x > 0.5;
    let morph_t = u.flags.w;
    if (locked_flat || morph_t >= 0.99) {
        out.ndotv = 1.0;
    } else {
        let p_end = select(in.pos_a, in.pos_b, end_t > 0.5);
        let view_dir = normalize(u.camera_pos_zoom.xyz - p_end);
        out.ndotv = dot(normalize(p_end), view_dir);
    }
    return out;
}

fn srgb(r: f32, g: f32, b: f32) -> vec3<f32> {
    return pow(vec3<f32>(r, g, b), vec3<f32>(2.2));
}

@fragment
fn fs_main(in: WindVertexOutput) -> @location(0) vec4<f32> {
    if (in.alpha <= 0.005 || in.ndotv < 0.02) {
        discard;
    }
    let edge_soft = 1.0 - smoothstep(0.35, 1.0, abs(in.across));
    let limb_fade = smoothstep(0.02, 0.16, in.ndotv);
    let a = in.alpha * edge_soft * limb_fade;
    if (a <= 0.005) {
        discard;
    }

    var col: vec3<f32>;
    if (in.kind > 0.5) {
        // Ocean current streamline colored by sea-surface thermal anomaly:
        // Cold polar currents (ice-blue/cyan) -> Neutral (aqua) -> Warm equatorial gyres (amber/coral-red).
        let t = clamp(in.thermal_c / 4.2, -1.0, 1.0);
        let c_cold    = srgb(0.26, 0.78, 1.00);
        let c_cool    = srgb(0.36, 0.90, 0.96);
        let c_neutral = srgb(0.68, 0.96, 0.90);
        let c_warm    = srgb(1.00, 0.72, 0.34);
        let c_hot     = srgb(1.00, 0.38, 0.26);

        if (t < 0.0) {
            let u_c = -t;
            col = mix(c_neutral, c_cool, smoothstep(0.05, 0.48, u_c));
            col = mix(col, c_cold, smoothstep(0.45, 0.95, u_c));
        } else {
            col = mix(c_neutral, c_warm, smoothstep(0.05, 0.48, t));
            col = mix(col, c_hot, smoothstep(0.45, 0.95, t));
        }
    } else {
        // Clean `earth.nullschool.net` luminous white-cyan -> soft mint -> bright lime wind trails!
        let s = clamp(in.speed / 1.10, 0.0, 1.0);
        let c_calm  = srgb(0.68, 0.88, 0.98);
        let c_mod   = srgb(0.76, 0.98, 0.86);
        let c_fast  = srgb(0.88, 1.00, 0.68);
        let c_storm = srgb(1.00, 0.86, 0.48);

        col = mix(c_calm, c_mod, smoothstep(0.08, 0.48, s));
        col = mix(col, c_fast, smoothstep(0.45, 0.82, s));
        col = mix(col, c_storm, smoothstep(0.82, 1.0, s));
    }

    // Match planet.wgsl sRGB output convention.
    let target_is_srgb = u.visual_params.w > 0.5;
    let out_col = select(pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), col, target_is_srgb);
    return vec4<f32>(out_col, a);
}
