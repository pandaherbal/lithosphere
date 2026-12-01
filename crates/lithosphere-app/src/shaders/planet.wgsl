// ============================================================================
// Lithosphere — Phase 2 Globe <-> Flat Projection Shader (WGSL)
// ============================================================================
// Renders the antimeridian-split, pole-safe Level-6 icosphere seamlessly across:
//   1. 3D Globe (`morph_t = 0.0`)
//   2. Smooth zoom-driven tangent-plane morph into Flat Web Mercator (`morph_t: 0 -> 1`)
//   3. Locked Flat 2D Orthographic Projections:
//        - 0: Web Mercator (EPSG:3857)
//        - 1: Equirectangular (Plate Carree)
//        - 2: Robinson (1974 5-degree table)
//        - 3: Mollweide (Equal-Area Newton-Raphson)
//
// Because vertices along the antimeridian (±180°) and poles (±90°) are pre-split
// on the CPU with unwrapped `lat_lon`, triangles never stretch across the map and
// `fwidth()` graticules have zero seam discontinuities.
// ============================================================================

const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;
const QUARTER_PI: f32 = 0.78539816339;
const MAX_MERCATOR_LAT: f32 = 1.4844222; // 85.05112878 deg -> y in [-PI, +PI]
const ROBINSON_Y_SCALE: f32 = 1.5933781; // 1.3523 / 0.8487

// Robinson 1974 lookup tables (every 5° from 0° to 90°), matching `lithosphere-core::projection`.
const ROBINSON_PLEN: array<f32, 19> = array<f32, 19>(
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962,
    0.8679, 0.8350, 0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
);

const ROBINSON_PDFE: array<f32, 19> = array<f32, 19>(
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571,
    0.6176, 0.6769, 0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
);

// Uniform buffer matching `struct PlanetUniforms` in renderer.rs (192 bytes, 16-byte aligned).
struct PlanetUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_zoom: vec4<f32>,
    hover_pos_active: vec4<f32>,
    // x = dark_mode, y = show_layout_guides, z = show_graticule, w = morph_t
    flags: vec4<f32>,
    // xyz = camera center unit direction, w = local Mercator tangent scale cos(center_lat)
    morph_center_dir_scale: vec4<f32>,
    // xyz = tangent East unit vector, w = Mercator center X
    morph_east_merc_x: vec4<f32>,
    // xyz = tangent North unit vector, w = Mercator center Y
    morph_north_merc_y: vec4<f32>,
    // x = flat_center_x, y = flat_center_y, z = flat_half_width, w = flat_half_height
    flat_camera: vec4<f32>,
    // x = locked_flat_mode (0/1), y = flat_projection_id (0..3), z = hover_flat_x, w = hover_flat_y
    proj_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: PlanetUniforms;

// Per-vertex input matching `PlanetVertex` in renderer.rs.
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) lat_lon: vec2<f32>,
    @location(2) elevation: f32,
};

// Interpolated vertex -> fragment payload.
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) sphere_pos: vec3<f32>,
    @location(1) lat_lon: vec2<f32>,
    @location(2) flat_xy: vec2<f32>,
    @location(3) elevation: f32,
};

// ----------------------------------------------------------------------------
// Map Projection Functions (exact mirror of `lithosphere-core/src/projection.rs`)
// ----------------------------------------------------------------------------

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

    let x = plen * lon;
    let sign_lat = select(-1.0, 1.0, lat >= 0.0);
    let y = sign_lat * ROBINSON_Y_SCALE * pdfe;
    return vec2<f32>(x, y);
}

fn project_mollweide(lat: f32, lon: f32) -> vec2<f32> {
    let clamped_lat = clamp(lat, -HALF_PI, HALF_PI);
    var theta = clamped_lat;

    if (abs(clamped_lat) >= HALF_PI - 1e-5) {
        theta = select(-HALF_PI, HALF_PI, clamped_lat >= 0.0);
    } else {
        let rhs = PI * sin(clamped_lat);
        // 7 Newton-Raphson iterations converge to f32 precision across all latitudes.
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

    let x = lon * cos(theta);
    let y = HALF_PI * sin(theta);
    return vec2<f32>(x, y);
}

fn project_flat(lat: f32, lon: f32, proj_id: u32) -> vec2<f32> {
    switch proj_id {
        case 1u: { return project_equirectangular(lat, lon); }
        case 2u: { return project_robinson(lat, lon); }
        case 3u: { return project_mollweide(lat, lon); }
        default: { return project_mercator(lat, lon); }
    }
}

// ----------------------------------------------------------------------------
// Vertex Shader
// ----------------------------------------------------------------------------

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.sphere_pos = in.position;
    out.lat_lon = in.lat_lon;
    out.elevation = in.elevation;

    let locked_flat = u.proj_params.x > 0.5;
    if (locked_flat) {
        // Locked 2D Flat orthographic view supporting all 4 live projections.
        let proj_id = u32(u.proj_params.y + 0.5);
        let flat_xy = project_flat(in.lat_lon.x, in.lat_lon.y, proj_id);
        let ndc_x = (flat_xy.x - u.flat_camera.x) / u.flat_camera.z;
        let ndc_y = (flat_xy.y - u.flat_camera.y) / u.flat_camera.w;
        out.flat_xy = flat_xy;
        out.clip_position = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
        return out;
    }

    // 3D Globe or smooth zoom-driven `Auto` Globe <-> Web Mercator morph.
    let morph_t = u.flags.w;
    let p_merc = project_mercator(in.lat_lon.x, in.lat_lon.y);
    out.flat_xy = p_merc;

    var world_pos = in.position;
    if (morph_t > 0.0001) {
        // Unfold smoothly onto the camera's local tangent plane at `center_dir`.
        // At `(center_lat, center_lon)`, `dx = dy = 0`, so the focal point never jumps!
        let merc_scale = u.morph_center_dir_scale.w;
        let dx = (p_merc.x - u.morph_east_merc_x.w) * merc_scale;
        let dy = (p_merc.y - u.morph_north_merc_y.w) * merc_scale;
        let p_tangent = u.morph_center_dir_scale.xyz
            + u.morph_east_merc_x.xyz * dx
            + u.morph_north_merc_y.xyz * dy;
        world_pos = mix(in.position, p_tangent, morph_t);
    }

    out.clip_position = u.view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}

// ----------------------------------------------------------------------------
// Anti-Aliased Cartographic Grid Helpers
// ----------------------------------------------------------------------------

fn grid_line_mask(coord_deg: f32, step_deg: f32, width_px: f32) -> f32 {
    let scaled = coord_deg / step_deg;
    let dist_to_line = abs(fract(scaled - 0.5) - 0.5);
    let fw = max(fwidth(scaled), 1e-4);
    let aa = dist_to_line / fw;
    return 1.0 - smoothstep(width_px * 0.5, width_px * 0.5 + 1.0, aa);
}

fn single_line_mask(value_deg: f32, width_px: f32) -> f32 {
    let fw = max(fwidth(value_deg), 1e-4);
    let aa = abs(value_deg) / fw;
    return 1.0 - smoothstep(width_px * 0.5, width_px * 0.5 + 1.0, aa);
}

// ----------------------------------------------------------------------------
// Fragment Shader
// ----------------------------------------------------------------------------

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.sphere_pos);
    let view_dir = normalize(u.camera_pos_zoom.xyz - n);
    let ndotv = clamp(dot(n, view_dir), 0.0, 1.0);

    let dark_mode = u.flags.x;
    let show_guides = u.flags.y;
    let show_graticule = u.flags.z;
    let morph_t = u.flags.w;
    let locked_flat = u.proj_params.x > 0.5;
    let proj_id = u32(u.proj_params.y + 0.5);

    // Pre-unwrapped per-triangle lat/lon in degrees (zero atan2 seam discontinuity at ±180°!).
    let lat_deg = in.lat_lon.x * (180.0 / PI);
    let lon_deg = in.lat_lon.y * (180.0 / PI);

    // 1. Theme-Matched Cartographic Base Palette (Linear RGB).
    let paper_ocean_eq = vec3<f32>(0.53, 0.72, 0.80);
    let paper_ocean_pole = vec3<f32>(0.42, 0.61, 0.72);
    let paper_ink = vec3<f32>(0.028, 0.032, 0.036);
    let paper_accent = vec3<f32>(0.045, 0.23, 0.56);
    let paper_ochre = vec3<f32>(0.88, 0.54, 0.08);

    let dark_ocean_eq = vec3<f32>(0.025, 0.055, 0.11);
    let dark_ocean_pole = vec3<f32>(0.015, 0.032, 0.07);
    let dark_ink = vec3<f32>(0.78, 0.84, 0.92);
    let dark_accent = vec3<f32>(0.09, 0.34, 0.72);
    let dark_ochre = vec3<f32>(0.88, 0.54, 0.08);

    let lat_factor = smoothstep(0.0, 90.0, abs(lat_deg));
    let base_paper = mix(paper_ocean_eq, paper_ocean_pole, lat_factor * 0.85);
    let base_dark = mix(dark_ocean_eq, dark_ocean_pole, lat_factor * 0.85);
    var color = mix(base_paper, base_dark, dark_mode);

    let ink_color = mix(paper_ink, dark_ink, dark_mode);
    let accent_color = mix(paper_accent, dark_accent, dark_mode);
    let ochre_color = mix(paper_ochre, dark_ochre, dark_mode);

    // 2. Soft 3D Studio Lighting (fades smoothly to flat drafting illumination as morph_t -> 1.0).
    let cam_dir = normalize(u.camera_pos_zoom.xyz);
    let cam_right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), cam_dir));
    let cam_up = cross(cam_dir, cam_right);
    let light_dir = normalize(cam_dir * 0.72 - cam_right * 0.45 + cam_up * 0.52);

    let diff = clamp(dot(n, light_dir), 0.0, 1.0);
    let hemi = 0.5 + 0.5 * n.y;
    let globe_shading = 0.62 + 0.34 * diff + 0.06 * hemi;
    let flat_shading = 0.94 + 0.04 * (1.0 - lat_factor);
    color *= mix(globe_shading, flat_shading, morph_t);

    // 3. Anti-Aliased Cartographic Graticule (clean across all projections & antimeridian!).
    if (show_graticule > 0.5) {
        // On 3D Globe & Mollweide, fade meridians smoothly near the poles so lines don't clump.
        let fade_poles = select(1.0, smoothstep(87.5, 74.0, abs(lat_deg)), !locked_flat || proj_id == 3u);
        let minor_lat = grid_line_mask(lat_deg, 15.0, 0.9);
        let minor_lon = grid_line_mask(lon_deg, 15.0, 0.9) * fade_poles;
        let minor_grid = max(minor_lat, minor_lon);

        let major_lat = grid_line_mask(lat_deg, 30.0, 1.25);
        let major_lon = grid_line_mask(lon_deg, 30.0, 1.25) * fade_poles;
        let major_grid = max(major_lat, major_lon);

        let equator = single_line_mask(lat_deg, 1.75);
        let prime_meridian = single_line_mask(lon_deg, 1.65) * fade_poles;
        let antimeridian = single_line_mask(180.0 - abs(lon_deg), 1.35) * fade_poles;

        let minor_alpha = mix(0.14, 0.16, dark_mode);
        let major_alpha = mix(0.24, 0.28, dark_mode);
        let axis_alpha = mix(0.48, 0.55, dark_mode);

        color = mix(color, ink_color, minor_grid * minor_alpha);
        color = mix(color, ink_color, major_grid * major_alpha);
        color = mix(color, accent_color, max(equator, prime_meridian) * axis_alpha);
        color = mix(color, ochre_color, antimeridian * 0.35 * (1.0 - morph_t));
    }

    // 4. Optional Layout Guides (Fine 5° Drafting Subdivision + Polar Exclusion Ring ±72°).
    if (show_guides > 0.5) {
        let pole_fade_fine = select(1.0, smoothstep(82.0, 62.0, abs(lat_deg)), !locked_flat || proj_id == 3u);
        let fine_lat = grid_line_mask(lat_deg, 5.0, 0.75);
        let fine_lon = grid_line_mask(lon_deg, 5.0, 0.75) * pole_fade_fine;
        let fine_grid = max(fine_lat, fine_lon);
        color = mix(color, accent_color, fine_grid * 0.22);

        let polar_ring = single_line_mask(abs(lat_deg) - 72.0, 1.8);
        color = mix(color, ochre_color, polar_ring * 0.75);
    }

    // 5. Cursor Surface Reticle (uniform circular ring in both 3D Globe and Flat 2D).
    if (u.hover_pos_active.w > 0.5) {
        var ring = 0.0;
        var dot_center = 0.0;

        if (locked_flat) {
            let d = length(in.flat_xy - u.proj_params.zw);
            let ring_r = 0.022 * u.flat_camera.w;
            let fw = max(fwidth(d), 1e-5);
            ring = 1.0 - smoothstep(fw * 0.6, fw * 1.9, abs(d - ring_r));
            dot_center = 1.0 - smoothstep(ring_r * 0.22, ring_r * 0.22 + fw, d);
        } else {
            let hover_dir = normalize(u.hover_pos_active.xyz);
            let ang = acos(clamp(dot(n, hover_dir), -1.0, 1.0));
            let cam_alt = max(length(u.camera_pos_zoom.xyz) - 1.0, 0.04);
            let ring_r = 0.009 * cam_alt;
            let fw = max(fwidth(ang), 1e-5);
            ring = 1.0 - smoothstep(fw * 0.6, fw * 1.9, abs(ang - ring_r));
            dot_center = 1.0 - smoothstep(ring_r * 0.22, ring_r * 0.22 + fw, ang);
        }

        color = mix(color, ink_color, ring * 0.85);
        color = mix(color, ochre_color, dot_center * 0.95);
    }

    // 6. Cartographic Ink Outline:
    //    - In 3D Globe: crisp silhouette limb contour (fades out as morph_t -> 1.0).
    //    - In Flat 2D: crisp outer map frame along ±180° and top/bottom latitude borders.
    let rim = 1.0 - smoothstep(0.08, 0.17, ndotv);
    let rim_alpha = mix(0.88, 0.78, dark_mode) * (1.0 - morph_t);
    color = mix(color, ink_color, rim * rim_alpha);

    if (morph_t > 0.35) {
        let is_mercator = !locked_flat || proj_id == 0u;
        let max_lat_deg = select(90.0, MAX_MERCATOR_LAT * (180.0 / PI), is_mercator);
        let edge_lon = single_line_mask(180.0 - abs(lon_deg), 2.4);
        let edge_lat = single_line_mask(max_lat_deg - abs(lat_deg), 2.4);
        let frame_mask = max(edge_lon, edge_lat);
        let frame_alpha = smoothstep(0.35, 0.95, morph_t) * mix(0.88, 0.82, dark_mode);
        color = mix(color, ink_color, frame_mask * frame_alpha);
    }

    return vec4<f32>(color, 1.0);
}
