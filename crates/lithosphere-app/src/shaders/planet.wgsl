// ============================================================================
// Lithosphere — Phase 4 Unified Planet Shader (WGSL)
// ============================================================================
// Supports 3D Globe, smooth zoom-driven Globe <-> Web Mercator morph (`morph_t`),
// and all 4 locked Flat 2D projections (Web Mercator, Equirectangular, Robinson,
// Mollweide) across all visual modes:
//   - 0: Google Maps Style (rainfall/biome tinted land + lakes + subtle hillshade)
//   - 1: Topographic Atlas (hypsometry + smooth bathymetry + lakes + hillshade)
//   - 2: Earth-like Satellite (Köppen-Geiger biome albedo + polar ice + lakes + Fresnel)
//   - 3: Scientific Data Overlays (selectable via `brush_viewport.y`):
//          0 = Tectonic Plates, 1 = Elevation Heatmap, 2 = Rainfall (mm/yr),
//          3 = Temperature (°C), 4 = Köppen-Geiger Climate, 5 = Wind & Ocean Currents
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

// Uniform buffer matching `struct PlanetUniforms` in renderer.rs (224 bytes, 16-byte aligned).
struct PlanetUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_zoom: vec4<f32>,
    hover_pos_active: vec4<f32>,
    // x = dark_mode, y = show_layout_guides, z = show_graticule, w = morph_t
    flags: vec4<f32>,
    morph_center_dir_scale: vec4<f32>,
    morph_east_merc_x: vec4<f32>,
    morph_north_merc_y: vec4<f32>,
    flat_camera: vec4<f32>,
    // x = locked_flat_mode (0/1), y = flat_projection_id (0..3), z = hover_flat_x, w = hover_flat_y
    proj_params: vec4<f32>,
    // x = visual_mode_id (0=Google, 1=Topographic, 2=Satellite, 3=Scientific),
    // y = sea_level_offset_m, z = show_plate_bounds, w = target_is_srgb (0/1)
    visual_params: vec4<f32>,
    // x = brush_radius_rad (>0 when painting), y = scientific_overlay_id (0..5),
    // z = viewport_w_px, w = viewport_h_px
    brush_viewport: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: PlanetUniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) lat_lon: vec2<f32>,
    @location(2) elevation: f32,
    @location(3) slope_en: vec2<f32>,
    @location(4) plate_meta: vec2<f32>,
    // x = rainfall_mm, y = temperature_c, z = biome_id (0..15), w = current_anomaly_c
    @location(5) climate_meta: vec4<f32>,
    // x = is_lake (0/1), y = is_locked (0/1), z = wind_zonal, w = wind_meridional
    @location(6) hydro_meta: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) sphere_pos: vec3<f32>,
    @location(1) lat_lon: vec2<f32>,
    @location(2) flat_xy: vec2<f32>,
    @location(3) elevation: f32,
    @location(4) slope_en: vec2<f32>,
    @location(5) plate_meta: vec2<f32>,
    @location(6) climate_meta: vec4<f32>,
    @location(7) hydro_meta: vec4<f32>,
    // Shortest wrapped longitude offset from camera center (used in Auto morph to prevent ±180° rips).
    @location(8) wrapped_dlon: f32,
};

// ----------------------------------------------------------------------------
// Map Projection Functions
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

// ----------------------------------------------------------------------------
// Vertex Shader
// ----------------------------------------------------------------------------

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.sphere_pos = in.position;
    out.lat_lon = in.lat_lon;
    out.elevation = in.elevation;
    out.slope_en = in.slope_en;
    out.plate_meta = in.plate_meta;
    out.climate_meta = in.climate_meta;
    out.hydro_meta = in.hydro_meta;

    let locked_flat = u.proj_params.x > 0.5;
    if (locked_flat) {
        let proj_id = u32(u.proj_params.y + 0.5);
        let flat_xy = project_flat(in.lat_lon.x, in.lat_lon.y, proj_id);
        let ndc_x = (flat_xy.x - u.flat_camera.x) / u.flat_camera.z;
        let ndc_y = (flat_xy.y - u.flat_camera.y) / u.flat_camera.w;
        out.flat_xy = flat_xy;
        out.wrapped_dlon = 0.0;
        out.clip_position = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
        return out;
    }

    let morph_t = u.flags.w;
    let p_merc = project_mercator(in.lat_lon.x, in.lat_lon.y);
    out.flat_xy = p_merc;

    // Wrap longitude delta into [-PI, +PI] so zooming near the ±180° antimeridian in Auto mode
    // unfolds continuously across the Pacific with ZERO seam splitting or V-shaped rips!
    let raw_dlon = p_merc.x - u.morph_east_merc_x.w;
    let wrapped_dlon = raw_dlon - (2.0 * PI) * round(raw_dlon / (2.0 * PI));
    out.wrapped_dlon = wrapped_dlon;

    var world_pos = in.position;
    if (morph_t > 0.0001) {
        let merc_scale = u.morph_center_dir_scale.w;
        let dx = wrapped_dlon * merc_scale;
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
// Color Space, Biomes & Scientific Color Ramps
// ----------------------------------------------------------------------------

fn srgb(r: f32, g: f32, b: f32) -> vec3<f32> {
    return pow(vec3<f32>(r, g, b), vec3<f32>(2.2));
}

fn hsv_to_linear(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
    let rgb = v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
    return pow(rgb, vec3<f32>(2.2));
}

fn topo_bathymetry(elev_m: f32) -> vec3<f32> {
    let trench   = srgb(0.11, 0.25, 0.46);
    let abyssal  = srgb(0.22, 0.44, 0.67);
    let bathyal  = srgb(0.35, 0.59, 0.79);
    let slope    = srgb(0.52, 0.74, 0.87);
    let shelf    = srgb(0.70, 0.86, 0.92);

    var col = mix(trench, abyssal, smoothstep(-9000.0, -5400.0, elev_m));
    col = mix(col, bathyal, smoothstep(-5400.0, -2900.0, elev_m));
    col = mix(col, slope, smoothstep(-2900.0, -1000.0, elev_m));
    col = mix(col, shelf, smoothstep(-1000.0, -40.0, elev_m));

    let band = fract(elev_m / 1200.0);
    let contour = 1.0 - smoothstep(0.0, max(fwidth(elev_m / 1200.0) * 1.4, 0.02), min(band, 1.0 - band));
    col = mix(col, trench * 0.88, contour * 0.14);
    return col;
}

// Layered freshwater/inland-sea lake depth bathymetry matching Topographic Atlas contour aesthetics.
fn topo_lake_bathymetry(depth_m: f32) -> vec3<f32> {
    let shallow = srgb(0.70, 0.87, 0.94);
    let mid     = srgb(0.44, 0.70, 0.87);
    let deep    = srgb(0.24, 0.49, 0.73);
    let abyss   = srgb(0.14, 0.32, 0.56);

    var col = mix(shallow, mid, smoothstep(5.0, 140.0, depth_m));
    col = mix(col, deep, smoothstep(120.0, 580.0, depth_m));
    col = mix(col, abyss, smoothstep(540.0, 2100.0, depth_m));

    // Crisp concentric lake depth contours every 120 m (mirrors ocean & inland-sea bathymetry rings).
    let band = fract(depth_m / 120.0);
    let contour = 1.0 - smoothstep(0.0, max(fwidth(depth_m / 120.0) * 1.4, 0.02), min(band, 1.0 - band));
    col = mix(col, abyss * 0.85, contour * 0.16);
    return col;
}

fn topo_hypsometry(elev_m: f32) -> vec3<f32> {
    let coast    = srgb(0.56, 0.73, 0.52);
    let plains   = srgb(0.75, 0.83, 0.58);
    let upland   = srgb(0.89, 0.82, 0.60);
    let highland = srgb(0.82, 0.62, 0.42);
    let alpine   = srgb(0.62, 0.44, 0.34);
    let snow     = srgb(0.95, 0.96, 0.98);

    var col = mix(coast, plains, smoothstep(0.0, 400.0, elev_m));
    col = mix(col, upland, smoothstep(350.0, 1200.0, elev_m));
    col = mix(col, highland, smoothstep(1150.0, 2600.0, elev_m));
    col = mix(col, alpine, smoothstep(2500.0, 4400.0, elev_m));
    col = mix(col, snow, smoothstep(4300.0, 6200.0, elev_m));
    return col;
}

// Seamless, artifact-free 3D value noise & fBm on the unit sphere for photographic satellite micro-detail.
fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

fn sat_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z) * 2.0 - 1.0;
}

fn sat_fbm3(p: vec3<f32>) -> f32 {
    let a = sat_noise3(p);
    let b = sat_noise3(p * 2.13 + vec3<f32>(7.1, 13.7, 5.3));
    let c = sat_noise3(p * 4.41 + vec3<f32>(19.3, 3.9, 11.7));
    return a * 0.55 + b * 0.30 + c * 0.15;
}

// Smooth, continuous physical Earth-like Satellite land albedo (zero discrete integer biome steps!).
fn satellite_land_albedo(
    n: vec3<f32>,
    lat_deg: f32,
    elev: f32,
    temp_c: f32,
    rain_mm: f32,
    slope_norm: f32,
) -> vec3<f32> {
    let detail = sat_fbm3(n * 22.0);
    let micro = sat_fbm3(n * 68.0);
    let abs_lat = abs(lat_deg);

    // Continuous Köppen moisture sufficiency ratio (eliminates hard biome boundaries & fake rings).
    let aridity_ref = max(20.0 * max(temp_c, 0.0) + 280.0, 260.0);
    let moist = (rain_mm + detail * 95.0 + micro * 35.0) / aridity_ref;
    let warmth = smoothstep(5.0, 23.0, temp_c);

    // 1. Arid desert -> semi-arid steppe/savanna -> lush temperate deciduous forest -> rainforest.
    //    Calibrated to real Earth (Köppen `moist = rain / p_thresh`):
    //      < 0.50 -> true desert (Sahara/Arabia/Gobi), 0.50..0.84 -> steppe/savanna,
    //      0.84+  -> lush green temperate broadleaf forest (London/Paris/Berlin ~600 mm/yr!).
    let hot_desert = mix(srgb(0.80, 0.71, 0.51), srgb(0.73, 0.60, 0.42), 0.5 + 0.45 * detail);
    let cool_desert = mix(srgb(0.70, 0.65, 0.52), srgb(0.63, 0.57, 0.45), 0.5 + 0.45 * detail);
    let desert_col = mix(cool_desert, hot_desert, warmth);

    let steppe_col = mix(srgb(0.55, 0.59, 0.36), srgb(0.62, 0.60, 0.34), warmth)
        * (0.95 + 0.09 * micro);

    // Sunlit Western/Central Europe temperate deciduous broadleaf forest & fertile meadows.
    let temp_forest = mix(srgb(0.28, 0.48, 0.21), srgb(0.43, 0.57, 0.26), 0.48 + 0.42 * detail)
        * (0.94 + 0.10 * micro);
    let rainforest = mix(srgb(0.14, 0.36, 0.15), srgb(0.20, 0.42, 0.18), 0.5 + 0.40 * detail)
        * (0.95 + 0.09 * micro);

    var veg = mix(desert_col, steppe_col, smoothstep(0.38, 0.72, moist));
    veg = mix(veg, temp_forest, smoothstep(0.66, 1.12, moist));
    let tropical_weight = smoothstep(1.35, 2.15, moist) * smoothstep(15.0, 22.0, temp_c);
    veg = mix(veg, rainforest, tropical_weight);

    // 2. Cold high-latitude zones: Boreal Taiga -> Mossy Tundra -> Polar Ice Cap.
    let taiga_col = mix(srgb(0.20, 0.35, 0.21), srgb(0.27, 0.40, 0.24), 0.5 + 0.4 * detail);
    let tundra_col = mix(srgb(0.47, 0.50, 0.38), srgb(0.54, 0.52, 0.43), 0.5 + 0.4 * detail);
    let snow_col = srgb(0.92, 0.95, 0.98);

    let taiga_t = smoothstep(6.0, -0.5, temp_c + detail * 1.2) * smoothstep(0.42, 0.85, moist);
    veg = mix(veg, taiga_col, taiga_t * 0.85);

    let tundra_t = smoothstep(-0.8, -6.8, temp_c + detail * 1.4);
    veg = mix(veg, tundra_col, tundra_t * 0.88);

    // 3. Natural weathered mountain ridges, alpine rock, and crisp crest-hugging snowlines.
    //    Forested foothills stay lush green up to real alpine timberline (~1,900–3,500 m).
    let upland_brown = mix(srgb(0.56, 0.48, 0.36), srgb(0.46, 0.41, 0.34), 0.5 + 0.45 * micro);
    let alpine_rock = mix(srgb(0.46, 0.42, 0.37), srgb(0.36, 0.34, 0.32), 0.5 + 0.45 * detail);

    let hill_rock = smoothstep(1900.0, 3550.0, elev + detail * 300.0);
    let steep_rock = smoothstep(0.34, 0.95, slope_norm) * smoothstep(1050.0, 2100.0, elev);
    let rock_blend = clamp(max(hill_rock * 0.88, steep_rock * 0.80), 0.0, 1.0);
    let rock_col = mix(upland_brown, alpine_rock, smoothstep(2800.0, 4600.0, elev + micro * 220.0));
    var col = mix(veg, rock_col, rock_blend);

    // Latitude-aware alpine snowline + polar ice cap (steep sheer cliffs shed snow cleanly).
    let snowline_m = mix(4650.0, 2100.0, smoothstep(22.0, 68.0, abs_lat))
        + detail * 320.0
        + micro * 150.0;
    let cliff_shed = 1.0 - smoothstep(0.70, 1.40, slope_norm) * 0.45;
    let alpine_snow = smoothstep(snowline_m, snowline_m + 1050.0, elev) * cliff_shed;
    let polar_ice = smoothstep(-7.2, -13.5, temp_c + detail * 1.6)
        * smoothstep(58.0, 72.0, abs_lat + detail * 3.0);
    col = mix(col, snow_col, clamp(max(alpine_snow, polar_ice), 0.0, 0.94));
    return col;
}

// Canonical textbook Köppen-Geiger climate classification map colors.
fn koppen_map_color(biome_id: u32) -> vec3<f32> {
    switch biome_id {
        case 1u:  { return srgb(0.00, 0.00, 0.85); } // Af
        case 2u:  { return srgb(0.00, 0.47, 1.00); } // Am
        case 3u:  { return srgb(0.27, 0.67, 0.98); } // Aw
        case 4u:  { return srgb(0.96, 0.14, 0.08); } // BWh
        case 5u:  { return srgb(0.98, 0.58, 0.56); } // BWk
        case 6u:  { return srgb(0.94, 0.64, 0.10); } // BSh
        case 7u:  { return srgb(0.97, 0.85, 0.42); } // BSk
        case 8u:  { return srgb(0.95, 0.95, 0.15); } // Csa
        case 9u:  { return srgb(0.75, 0.96, 0.32); } // Cfa
        case 10u: { return srgb(0.42, 0.95, 0.32); } // Cfb
        case 11u: { return srgb(0.08, 0.92, 0.92); } // Dfa
        case 12u: { return srgb(0.22, 0.72, 0.92); } // Dfb
        case 13u: { return srgb(0.06, 0.49, 0.49); } // Dfc
        case 14u: { return srgb(0.68, 0.68, 0.68); } // ET
        case 15u: { return srgb(0.92, 0.95, 0.99); } // EF
        default:  { return srgb(0.84, 0.89, 0.93); } // Ocean neutral
    }
}

fn rainfall_heatmap(rain_mm: f32) -> vec3<f32> {
    let dry    = srgb(0.86, 0.75, 0.49); //   50 mm
    let semi   = srgb(0.72, 0.84, 0.52); //  400 mm
    let mod_r  = srgb(0.32, 0.72, 0.58); // 1000 mm
    let wet    = srgb(0.14, 0.48, 0.72); // 1800 mm
    let deluge = srgb(0.10, 0.21, 0.58); // 3000+ mm
    var c = mix(dry, semi, smoothstep(80.0, 450.0, rain_mm));
    c = mix(c, mod_r, smoothstep(420.0, 1100.0, rain_mm));
    c = mix(c, wet, smoothstep(1050.0, 1950.0, rain_mm));
    c = mix(c, deluge, smoothstep(1900.0, 3200.0, rain_mm));
    return c;
}

fn temperature_heatmap(temp_c: f32) -> vec3<f32> {
    let polar = srgb(0.22, 0.25, 0.66); // -30 C
    let cold  = srgb(0.24, 0.64, 0.88); //  -5 C
    let mild  = srgb(0.58, 0.84, 0.52); //  10 C
    let warm  = srgb(0.96, 0.80, 0.28); //  22 C
    let hot   = srgb(0.84, 0.20, 0.14); //  34 C
    var c = mix(polar, cold, smoothstep(-30.0, -5.0, temp_c));
    c = mix(c, mild, smoothstep(-5.0, 11.0, temp_c));
    c = mix(c, warm, smoothstep(11.0, 22.0, temp_c));
    c = mix(c, hot, smoothstep(22.0, 33.0, temp_c));
    return c;
}

fn compute_hillshade(slope_en: vec2<f32>, strength: f32) -> f32 {
    let s = clamp(slope_en * (strength / 42000.0), vec2<f32>(-1.35), vec2<f32>(1.35));
    let relief_n = normalize(vec3<f32>(-s.x, -s.y, 1.0));
    let l1 = normalize(vec3<f32>(-0.62, 0.62, 0.48));
    let l2 = normalize(vec3<f32>(-0.30, 0.78, 0.55));
    let shade = 0.65 * clamp(dot(relief_n, l1), 0.0, 1.0) + 0.35 * clamp(dot(relief_n, l2), 0.0, 1.0);
    return mix(0.68, 1.20, shade);
}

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

    // Discard any antipodal wrap-around stretched triangle from the far side of the Earth
    // during Auto morph (`wrapped_dlon` jumps ±2*PI strictly 180° opposite the camera).
    if (!locked_flat && morph_t > 0.001) {
        let actual_dlon = atan2(n.x, n.z) - u.morph_east_merc_x.w;
        let wrap_err = abs(sin(0.5 * (in.wrapped_dlon - actual_dlon)));
        if (wrap_err > 0.25) {
            discard;
        }
    }

    let visual_mode = u32(u.visual_params.x + 0.5);
    let elev = in.elevation - u.visual_params.y;
    let show_plate_bounds = u.visual_params.z > 0.5;
    let sci_overlay = u32(u.brush_viewport.y + 0.5);

    let lat_deg = in.lat_lon.x * (180.0 / PI);
    let lon_deg = in.lat_lon.y * (180.0 / PI);
    let rain_mm = in.climate_meta.x;
    let temp_c = in.climate_meta.y;
    let biome_id = u32(clamp(in.climate_meta.z + 0.5, 0.0, 15.0));
    let current_c = in.climate_meta.w;
    let lake_sdf = in.hydro_meta.x;
    let lake_fw = max(fwidth(lake_sdf), 1.0);
    // Highland lakes use a continuous signed waterline field (`water_surface - terrain_elev`),
    // contouring strictly at `0.0` just like ocean/inland-sea coastlines for smooth natural shores!
    let lake_depth = max(lake_sdf, 0.0);
    let lake_mask = smoothstep(0.0, lake_fw * 0.95, lake_sdf);
    let lake_shore = select(
        0.0,
        (1.0 - smoothstep(lake_fw * 0.35, lake_fw * 1.75, lake_sdf))
            * smoothstep(0.0, lake_fw * 0.45, lake_sdf),
        lake_sdf > 0.0,
    );
    let lock_mask = smoothstep(0.38, 0.65, in.hydro_meta.y);

    let paper_ink = srgb(0.094, 0.102, 0.110);
    let dark_ink  = srgb(0.910, 0.929, 0.961);
    let accent_color = mix(srgb(0.227, 0.525, 0.784), srgb(0.294, 0.612, 0.886), dark_mode);
    let ochre_color  = srgb(0.949, 0.757, 0.306);
    let ink_color = mix(paper_ink, dark_ink, dark_mode);

    // Evaluate coastline mask & stroke strictly on the `elev > 0 m` side: a submerged continental
    // shelf (`-4 m .. -40 m`) bordering deep ocean (`-3800 m`) has huge `fwidth(elev)`, which
    // previously caused `abs(elev) < fwidth * 1.45` to draw false ghost outlines out in the ocean!
    let coast_fw = max(fwidth(elev), 1.0);
    let land_mask = smoothstep(0.0, coast_fw * 0.95, elev);
    let coast_stroke = select(
        0.0,
        (1.0 - smoothstep(coast_fw * 0.35, coast_fw * 1.75, elev)) * smoothstep(0.0, coast_fw * 0.45, elev),
        elev > 0.0,
    );

    // ------------------------------------------------------------------------
    // 1. Visual Mode Surface Albedo & Relief Hillshade
    // ------------------------------------------------------------------------
    var color = vec3<f32>(0.0);

    if (visual_mode == 0u) {
        // Mode 0: Google Maps Style (Phase 5 Default — crisp #aad3df ocean with subtle shelf sheen,
        // #f5f3ef cream land, rainfall/biome #d8ead2 soft green vegetation, alpine tint & crisp coast)
        let gm_ocean  = srgb(0.667, 0.827, 0.875); // #aad3df
        let gm_shelf  = srgb(0.715, 0.858, 0.898);
        let gm_land   = srgb(0.961, 0.953, 0.937); // #f5f3ef
        let gm_veg    = srgb(0.847, 0.918, 0.824); // #d8ead2
        let gm_alpine = srgb(0.905, 0.890, 0.858);
        let gm_ice    = srgb(0.965, 0.978, 0.992);

        let ocean_col = mix(gm_ocean, gm_shelf, smoothstep(-1400.0, -40.0, elev) * 0.55);
        let veg_blend = smoothstep(300.0, 1450.0, rain_mm) * (1.0 - smoothstep(2400.0, 4200.0, elev));
        var land_col = mix(gm_land, gm_veg, veg_blend * 0.86);
        land_col = mix(land_col, gm_alpine, smoothstep(2200.0, 4600.0, elev) * 0.65);
        if (biome_id == 15u) {
            land_col = mix(land_col, gm_ice, 0.85);
        }
        let land_hill = compute_hillshade(in.slope_en, 0.65);
        color = mix(ocean_col, land_col * land_hill, land_mask);
        color = mix(color, gm_ocean, lake_mask * land_mask);
        let shore_line = max(coast_stroke, lake_shore * land_mask);
        color = mix(color, srgb(0.45, 0.62, 0.70), shore_line * 0.78);
    } else if (visual_mode == 1u) {
        // Mode 1: Topographic Atlas (with bathymetric depth shading & crisp shorelines on lakes!)
        let sea_col = topo_bathymetry(elev);
        let land_col = topo_hypsometry(elev);
        let lake_col = topo_lake_bathymetry(lake_depth);

        let sea_hill = compute_hillshade(in.slope_en, 0.85);
        let land_hill = compute_hillshade(in.slope_en, 1.85);

        color = mix(sea_col * sea_hill, land_col * land_hill, land_mask);
        color = mix(color, lake_col * mix(1.0, sea_hill, 0.45), lake_mask * land_mask);
        let shore_line = max(coast_stroke, lake_shore * land_mask);
        color = mix(color, paper_ink, shore_line * 0.78);
    } else if (visual_mode == 2u) {
        // Mode 2: Earth-like Satellite (continuous physical climate/relief + seamless 3D fBm detail)
        let sea_tex = sat_fbm3(n * 18.0);
        let sat_abyss = srgb(0.05, 0.14, 0.34);
        let sat_deep  = srgb(0.08, 0.23, 0.47);
        let sat_mid_o = srgb(0.14, 0.37, 0.61);
        let sat_shelf = srgb(0.31, 0.63, 0.78);
        let sat_shoal = srgb(0.45, 0.76, 0.85);

        var sat_ocean = mix(sat_abyss, sat_deep, smoothstep(-6800.0, -3000.0, elev));
        sat_ocean = mix(sat_ocean, sat_mid_o, smoothstep(-2900.0, -950.0, elev));
        sat_ocean = mix(sat_ocean, sat_shelf, smoothstep(-950.0, -190.0, elev));
        sat_ocean = mix(sat_ocean, sat_shoal, smoothstep(-200.0, -15.0, elev));
        let sea_hill = compute_hillshade(in.slope_en, 0.55);
        sat_ocean = sat_ocean * mix(0.92, 1.07, (sea_hill - 0.68) / 0.52) * (0.97 + 0.05 * sea_tex);

        let slope_norm = length(in.slope_en) / 42000.0;
        let sat_land = satellite_land_albedo(n, lat_deg, elev, temp_c, rain_mm, slope_norm);

        // Add subtle procedural micro-relief normal perturbation on hills & mountains for crisp detail.
        let micro_amp = smoothstep(250.0, 2200.0, elev) * 5800.0;
        let micro_slope = vec2<f32>(
            sat_fbm3(n * 82.0),
            sat_fbm3(n * 82.0 + vec3<f32>(17.3, 9.1, 23.7)),
        ) * micro_amp;
        let hill = compute_hillshade(in.slope_en + micro_slope, 1.38);

        color = mix(sat_ocean, sat_land * hill, land_mask);
        let sat_lake = mix(
            srgb(0.32, 0.63, 0.77),
            srgb(0.11, 0.28, 0.50),
            smoothstep(15.0, 680.0, lake_depth),
        );
        color = mix(color, sat_lake, lake_mask * land_mask);

        let cam_dir = normalize(u.camera_pos_zoom.xyz);
        let half_v = normalize(cam_dir + view_dir);
        let spec = pow(clamp(dot(n, half_v), 0.0, 1.0), 32.0) * (1.0 - land_mask) * (1.0 - morph_t);
        color += vec3<f32>(0.16, 0.22, 0.28) * spec;
    } else {
        // Mode 3: Scientific Data Overlays (6 selectable layers)
        let hill = compute_hillshade(in.slope_en, 1.05);
        if (sci_overlay == 0u) {
            // 0: Tectonic Plates
            let plate_col = hsv_to_linear(in.plate_meta.x, mix(0.45, 0.62, land_mask), mix(0.56, 0.84, land_mask));
            color = plate_col * hill;
            color = mix(color, paper_ink, coast_stroke * 0.55);
            color = mix(color, paper_ink, smoothstep(0.35, 0.85, in.plate_meta.y) * 0.82);
        } else if (sci_overlay == 1u) {
            // 1: Elevation Heatmap (-9000 m .. +7000 m)
            let norm_e = clamp((elev + 8000.0) / 14500.0, 0.0, 1.0);
            let e_col = hsv_to_linear(mix(0.68, 0.02, norm_e), 0.72, 0.86);
            color = e_col * hill;
            color = mix(color, paper_ink, coast_stroke * 0.85);
        } else if (sci_overlay == 2u) {
            // 2: Annual Rainfall (mm/yr)
            let r_col = rainfall_heatmap(rain_mm);
            let sea_muted = srgb(0.80, 0.86, 0.90);
            color = mix(sea_muted, r_col * hill, land_mask);
            color = mix(color, paper_ink, coast_stroke * 0.72);
        } else if (sci_overlay == 3u) {
            // 3: Mean Annual Temperature (°C)
            let t_col = temperature_heatmap(temp_c);
            color = mix(t_col * 0.82, t_col * hill, land_mask);
            color = mix(color, paper_ink, coast_stroke * 0.72);
        } else if (sci_overlay == 4u) {
            // 4: Köppen-Geiger Climate Zones
            let k_col = koppen_map_color(biome_id);
            let sea_col = srgb(0.83, 0.89, 0.93);
            color = mix(sea_col, k_col * mix(0.88, 1.05, hill - 0.68), land_mask);
            color = mix(color, paper_ink, coast_stroke * 0.78);
        } else {
            // 5: 6-Band Prevailing Winds & Warm/Cold Ocean Gyres
            let w_zonal = in.hydro_meta.z;
            let w_merid = in.hydro_meta.w;
            let w_speed = clamp(length(vec2<f32>(w_zonal, w_merid)), 0.0, 1.2);

            // Ocean shows warm (coral-orange) vs cold (deep cyan-blue) gyre anomalies.
            let warm_cur = srgb(0.92, 0.36, 0.20);
            let neut_cur = srgb(0.24, 0.48, 0.68);
            let cold_cur = srgb(0.10, 0.25, 0.65);
            var ocean_cur = neut_cur;
            if (current_c >= 0.0) {
                ocean_cur = mix(neut_cur, warm_cur, clamp(current_c / 4.0, 0.0, 1.0));
            } else {
                ocean_cur = mix(neut_cur, cold_cur, clamp(-current_c / 4.0, 0.0, 1.0));
            }

            // Land shows Easterly (teal-blue) vs Westerly (ochre-gold) wind jet intensity.
            let east_jet = srgb(0.20, 0.62, 0.70);
            let west_jet = srgb(0.88, 0.68, 0.24);
            let land_wind = mix(east_jet, west_jet, smoothstep(-0.25, 0.25, w_zonal)) * (0.65 + 0.45 * w_speed);

            // Animated-style streamline bands aligned with wind vector phase.
            let phase = (lon_deg * w_merid - lat_deg * w_zonal) * 0.45;
            let stripe = smoothstep(0.72, 0.96, abs(sin(phase))) * w_speed * 0.28;

            color = mix(ocean_cur, land_wind * hill, land_mask);
            color = mix(color, srgb(0.98, 0.98, 0.98), stripe);
            color = mix(color, paper_ink, coast_stroke * 0.75);
        }
    }

    // Optional plate boundary overlay in any non-Plates mode.
    if (show_plate_bounds && !(visual_mode == 3u && sci_overlay == 0u)) {
        let bound = smoothstep(0.40, 0.88, in.plate_meta.y);
        color = mix(color, ochre_color, bound * 0.72);
    }

    // Visual highlight for erosion-locked cells while a paint brush tool is active.
    let brush_r_rad = u.brush_viewport.x;
    if (brush_r_rad > 0.001 && lock_mask > 0.05) {
        let hatch = step(0.5, fract((lat_deg + lon_deg) * 1.4));
        color = mix(color, ochre_color, lock_mask * (0.20 + 0.22 * hatch));
    }

    // ------------------------------------------------------------------------
    // 2. Soft 3D Studio Globe Shading & Satellite Fresnel Limb
    // ------------------------------------------------------------------------
    let cam_dir = normalize(u.camera_pos_zoom.xyz);
    let cam_right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), cam_dir));
    let cam_up = cross(cam_dir, cam_right);
    let light_dir = normalize(cam_dir * 0.74 - cam_right * 0.42 + cam_up * 0.52);

    let diff = clamp(dot(n, light_dir), 0.0, 1.0);
    let globe_light = 0.74 + 0.30 * diff;
    color *= mix(globe_light, 1.0, morph_t);

    if (visual_mode == 2u) {
        let fresnel = pow(1.0 - ndotv, 3.2) * (1.0 - morph_t);
        color = mix(color, srgb(0.48, 0.76, 1.0), fresnel * 0.65);
    }

    // ------------------------------------------------------------------------
    // 3. Anti-Aliased Cartographic Graticule
    // ------------------------------------------------------------------------
    if (show_graticule > 0.5) {
        let fade_poles = select(1.0, smoothstep(87.5, 74.0, abs(lat_deg)), !locked_flat || proj_id == 3u);
        let minor_lat = grid_line_mask(lat_deg, 15.0, 0.85);
        let minor_lon = grid_line_mask(lon_deg, 15.0, 0.85) * fade_poles;
        let minor_grid = max(minor_lat, minor_lon);

        let major_lat = grid_line_mask(lat_deg, 30.0, 1.15);
        let major_lon = grid_line_mask(lon_deg, 30.0, 1.15) * fade_poles;
        let major_grid = max(major_lat, major_lon);

        let equator = single_line_mask(lat_deg, 1.55);
        let prime_meridian = single_line_mask(lon_deg, 1.45) * fade_poles;

        let graticule_ink = select(paper_ink, dark_ink, visual_mode == 2u || dark_mode > 0.5);
        color = mix(color, graticule_ink, minor_grid * 0.11);
        color = mix(color, graticule_ink, major_grid * 0.20);
        color = mix(color, accent_color, max(equator, prime_meridian) * 0.36);
    }

    // ------------------------------------------------------------------------
    // 4. Optional Layout Guides (5° Drafting Grid & ±72° Polar Exclusion Ring)
    // ------------------------------------------------------------------------
    if (show_guides > 0.5) {
        let pole_fade_fine = select(1.0, smoothstep(82.0, 62.0, abs(lat_deg)), !locked_flat || proj_id == 3u);
        let fine_lat = grid_line_mask(lat_deg, 5.0, 0.70);
        let fine_lon = grid_line_mask(lon_deg, 5.0, 0.70) * pole_fade_fine;
        let fine_grid = max(fine_lat, fine_lon);
        color = mix(color, accent_color, fine_grid * 0.20);

        let polar_ring = single_line_mask(abs(lat_deg) - 72.0, 1.8);
        color = mix(color, ochre_color, polar_ring * 0.80);
    }

    // ------------------------------------------------------------------------
    // 5. Cursor Reticle & Live Spherical Brush Radius Footprint
    // ------------------------------------------------------------------------
    if (u.hover_pos_active.w > 0.5) {
        let hover_dir = normalize(u.hover_pos_active.xyz);
        let ang = acos(clamp(dot(n, hover_dir), -1.0, 1.0));

        if (brush_r_rad > 0.001) {
            // Paint brush active: render exact spherical brush radius outline + subtle fill.
            let fw = max(fwidth(ang), 1e-4);
            let brush_ring = 1.0 - smoothstep(fw * 0.7, fw * 2.2, abs(ang - brush_r_rad));
            let brush_fill = 1.0 - smoothstep(brush_r_rad - fw, brush_r_rad + fw, ang);
            let center_dot = 1.0 - smoothstep(fw * 1.5, fw * 3.0, ang);
            color = mix(color, ochre_color, brush_fill * 0.14);
            color = mix(color, paper_ink, brush_ring * 0.92);
            color = mix(color, ochre_color, center_dot * 0.95);
        } else if (locked_flat) {
            let d = length(in.flat_xy - u.proj_params.zw);
            let ring_r = 0.022 * u.flat_camera.w;
            let fw = max(fwidth(d), 1e-5);
            let ring = 1.0 - smoothstep(fw * 0.6, fw * 1.9, abs(d - ring_r));
            let dot_center = 1.0 - smoothstep(ring_r * 0.22, ring_r * 0.22 + fw, d);
            color = mix(color, paper_ink, ring * 0.90);
            color = mix(color, ochre_color, dot_center * 0.98);
        } else {
            let cam_alt = max(length(u.camera_pos_zoom.xyz) - 1.0, 0.04);
            let ring_r = 0.009 * cam_alt;
            let fw = max(fwidth(ang), 1e-5);
            let ring = 1.0 - smoothstep(fw * 0.6, fw * 1.9, abs(ang - ring_r));
            let dot_center = 1.0 - smoothstep(ring_r * 0.22, ring_r * 0.22 + fw, ang);
            color = mix(color, paper_ink, ring * 0.90);
            color = mix(color, ochre_color, dot_center * 0.98);
        }
    }

    // ------------------------------------------------------------------------
    // 6. Cartographic Ink Rim (3D Globe) & Outer Map Frame (Flat 2D)
    // ------------------------------------------------------------------------
    let rim = 1.0 - smoothstep(0.08, 0.16, ndotv);
    let rim_alpha = mix(0.88, 0.78, dark_mode) * (1.0 - morph_t);
    color = mix(color, ink_color, rim * rim_alpha);

    if (morph_t > 0.35) {
        let is_mercator = !locked_flat || proj_id == 0u;
        let max_lat_deg = select(90.0, MAX_MERCATOR_LAT * (180.0 / PI), is_mercator);
        // Only draw the vertical ±180° outer border in locked Flat mode (Auto wraps seamlessly!).
        let edge_lon = select(0.0, single_line_mask(180.0 - abs(lon_deg), 2.4), locked_flat);
        let edge_lat = single_line_mask(max_lat_deg - abs(lat_deg), 2.4);
        let frame_mask = max(edge_lon, edge_lat);
        let frame_alpha = smoothstep(0.35, 0.95, morph_t) * mix(0.88, 0.82, dark_mode);
        color = mix(color, ink_color, frame_mask * frame_alpha);
    }

    // Convert linear RGB -> sRGB when rendering into a non-sRGB swapchain (e.g. Bgra8Unorm).
    if (u.visual_params.w < 0.5) {
        color = pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    }

    return vec4<f32>(color, 1.0);
}
