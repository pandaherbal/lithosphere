# Lithosphere — Master Architecture & Engineering Specification

## 1. Project Overview
**Lithosphere** is an open-source, cross-platform (Windows & Linux) Earth-like globe generator and cartography studio written in **Rust**. Unlike fantasy-stamp mapmakers, Lithosphere simulates planetary geography from first principles on a 3D sphere: force-driven plate tectonics drive topography, topography and latitude drive climate and rainfall-weighted hydrology, and an optional multi-era cultural/political layer generates realistic borders, political styles, and labels.

### Core Design Pillars
1. **3D-First, Projection-Agnostic:** All simulation runs on a spherical mesh. Rendering seamlessly morphs between a **3D Globe** (zoomed out) and **Web Mercator (EPSG:3857)** (zoomed in), and also supports locked flat 2D map views across multiple live projections.
2. **Hybrid Creation:** Users can generate worlds procedurally *and* paint manual overrides (plates, elevation, coastlines, capitals, borders) at any time without breaking downstream physics.
3. **Decoupled Presentation:** Every visual style (Google Maps-style, Topographic Atlas, Satellite, Scientific Overlays) reads the exact same world data and works identically in 3D Globe, Flat projections, and exported tiles.
4. **Optional Human Geography:** Physical geography (`PhysicalPlanet`) is completely independent of borders, cultures, and cities (`Option<PoliticalLayer>`).

---

## 2. Tech Stack & Workspace Structure

### Stack
- **Language:** Rust (latest stable)
- **GUI & Windowing:** `eframe` + `egui` (with the `wgpu` feature enabled)
- **3D Rendering:** `eframe::wgpu` (DirectX 12 on Windows, Vulkan on Linux via WGSL shaders)
- **Parallelism:** `rayon` (CPU simulation & tile export) + `std::thread` / `crossbeam-channel` (background worker so the UI never blocks)
- **2D Vector Tile Rasterization:** `tiny-skia` (crisp borders and rivers on exported tiles)

> **CRITICAL DEPENDENCY RULE:** Do **not** add a standalone `wgpu` crate to `lithosphere-app/Cargo.toml` unless pinned to the exact minor version re-exported by `eframe`. Always import `eframe::wgpu` directly to prevent version-mismatch compile errors.

### Cargo Workspace Layout
```text
lithosphere/
├── Cargo.toml                                        # Workspace root (includes dev profile optimizations)
├── LICENSE                                           # Dual MIT / Apache-2.0
├── ARCHITECTURE.md                                   # This specification
├── docs/
│   └── country_prefixes_and_political_styles_guide.md # Canonical political style & prefix taxonomy
└── crates/
    ├── lithosphere-core/                             # Pure Rust simulation library (zero GUI/wgpu deps)
    │   ├── Cargo.toml
    │   └── src/
    │       ├── lib.rs
    │       ├── world.rs                              # Top-level World, PhysicalPlanet, dirty-layer DAG
    │       ├── sphere.rs                             # Subdivided icosphere, adjacency, spatial lookup, LOD
    │       ├── tectonics.rs                          # Force-driven Wilson-cycle drift, subduction, suturing, rifting
    │       ├── overrides.rs                          # Hybrid user paint/edit delta layers
    │       ├── hydrology.rs                          # Priority-flood, lakes, rainfall flux, erosion, river vectors
    │       ├── climate.rs                            # 6-band winds, ocean gyres, precipitation, Koppen biomes
    │       ├── political/
    │       │   ├── mod.rs                            # Option<PoliticalLayer>, Era presets, Max Countries
    │       │   ├── culture.rs                        # Cultures, nomadic vs settled, naming seeds
    │       │   ├── borders.rs                        # Terrain-affinity Dijkstra, bordergore, regional colonial cuts
    │       │   ├── vectors.rs                        # Watertight dual-edge extraction, midpoint noise, Chaikin
    │       │   ├── styles.rs                         # 3-era political style engine, stacking & one-word names
    │       │   └── names.rs                          # Procedural names + strict paired directional sibling rules
    │       ├── io.rs                                 # .litho project save/load (bincode + zstd)
    │       ├── import.rs                             # (Phase 7) Real Earth / GeoTIFF heightmap sampler
    │       └── export.rs                             # EPSG:3857 XYZ tiles, 2D projections, GeoJSON, SVG, PNG
    └── lithosphere-app/                              # Desktop application (eframe + wgpu + egui)
        ├── Cargo.toml
        └── src/
            ├── main.rs                               # eframe bootstrap & Ink-and-Paper theme setup
            ├── app.rs                                # App state, background worker bridge, dirty flags
            ├── camera.rs                             # Smooth orbit/pan/zoom + Globe <-> Flat morph_t
            ├── renderer.rs                           # wgpu pipelines (planet mesh, vector borders, rivers)
            ├── labels.rs                             # Screen-space vector label projection, wrapping, culling
            ├── tools.rs                              # 3D/2D raycast picking & hybrid paint brushes
            ├── ui/
            │   ├── mod.rs                            # Viewport-first Ink & Paper layout (rail, inspector, HUD)
            │   ├── tectonics_panel.rs
            │   ├── terrain_panel.rs
            │   ├── world_era_panel.rs
            │   └── style_export_panel.rs
            └── shaders/
                ├── planet.wgsl                       # Globe <-> Flat projection shader + all visual modes
                └── lines.wgsl                        # Screen-space width-invariant border & dynamic river polylines
```

### Root `Cargo.toml` Dev Profile (Disk & FPS Friendly)
```toml
[profile.dev]
debug = 0            # Cuts target/debug/ disk size by ~40-60%

[profile.dev.package."*"]
opt-level = 2        # Keeps wgpu/egui and simulation fast even in dev builds
```

### Core Dependencies
- **`lithosphere-core`:** `glam`, `rayon`, `noise`, `rand`, `rand_chacha`, `serde`, `bincode`, `zstd`, `image`, `tiny-skia`, `serde_json`
- **`lithosphere-app`:** `eframe` (`features = ["wgpu"]`), `bytemuck`, `crossbeam-channel`, `rfd` (native file dialogs)

---

## 3. Spherical Data Model & Resolution Strategy

### Subdivided Icosphere (SoA Layout)
All planetary fields live on a subdivided icosphere stored in **Structure of Arrays (SoA)** layout for cache locality, `rayon` parallelism, and zero-copy GPU uploads.
- **Level 6 (Default Live Resolution):** `40,962` vertices (~100 km cell spacing on Earth). Fast enough for real-time time-stepped plate drift.
- **Level 7 (Optional High-Res Subdivision):** `163,842` vertices (~50 km spacing). Users can optionally click **Subdivide to High-Res** after freezing tectonics to generate crisp coastlines, fine tributary rivers, and detailed borders.

```rust
pub struct World {
    pub seed: u64,
    pub physical: PhysicalPlanet,
    pub overrides: OverrideLayer,
    pub political: Option<PoliticalLayer>, // None when Uninhabited / Physical Only
}

pub struct PhysicalPlanet {
    pub level: u8,                  // 6 (live) or 7 (high-res)
    pub age_myr: f32,               // Elapsed geological time in millions of years
    pub positions: Vec<glam::Vec3>, // Unit sphere coordinates
    pub neighbors: Vec<[u32; 6]>,   // Adjacency (pentagons use u32::MAX in slot 5)
    pub triangles: Vec<[u32; 3]>,   // Indexed mesh for wgpu & barycentric sampling

    // Tectonic & Elevation fields
    pub plate_id: Vec<u16>,
    pub crust_type: Vec<CrustType>, // Oceanic | Continental
    pub crust_age: Vec<f32>,        // Myr (older oceanic crust is denser/deeper)
    pub elevation: Vec<f32>,        // Meters relative to sea level (-11000.0 .. +9000.0)

    // Hydrology & Climate fields
    pub flow_dir: Vec<u32>,         // Downstream neighbor index (or u32::MAX for sinks/ocean)
    pub flux: Vec<f32>,             // Rainfall-weighted accumulated water discharge (rivers)
    pub temperature: Vec<f32>,      // Mean annual Celsius
    pub rainfall: Vec<f32>,         // Annual mm
    pub wind: Vec<glam::Vec3>,      // Tangent wind vector
    pub biome: Vec<u8>,             // Simplified Koppen-Geiger ID
}
```

---

## 4. Simulation Pipeline (Dependency DAG)

Each stage caches its output. Editing an upstream stage marks only downstream stages dirty. Hydrology is split around Climate so rain shadows directly govern where major river systems form:

`Tectonics` -> `Overrides` -> `Hydrology Pass 1 (Depression Fill & Base Erosion)` -> `Climate & Biomes` -> `Hydrology Pass 2 (Rainfall-Weighted Flux, Lakes & River Vectors)` -> `Political & Labels (Optional)` -> `Render / Export`

### 4.1 Time-Stepped Plate Tectonics (`tectonics.rs`)
Uses a **force-driven spherical advection & Wilson-cycle model** (prevents unrealistic "plates chasing one another"):
1. **Initialization:** Seed 15–22 plates (7–8 major, ~10–14 minor) using noise-perturbed spherical Voronoi. Assign ~65–70% area as dense oceanic crust and ~30–35% as buoyant continental crust.
2. **Force-Driven Euler Poles (No Chasing):**
   - Compute each plate's Euler rotation vector from **Ridge Push** (away from young divergent boundaries) and **Slab Pull** (toward subduction zones with old, dense oceanic crust, `crust_age > 50 Myr`).
   - Enforce a **No-Net-Rotation (NNR)** frame every step (`sum(area_i * omega_i) = 0`) so the lithosphere cannot globally spin in one direction.
3. **Time Step (`dt = 2.0..5.0 Myr`):**
   - Rotate plate crust samples by `Quat::from_axis_angle(axis, speed * dt)` and resample onto the base icosphere.
   - **Oceanic vs. Continental Collision:** Dense oceanic crust subducts (deep trench); continental margin thickens and uplifts (coastal mountain range + volcanic arc).
   - **Oceanic vs. Oceanic Collision:** Older, denser oceanic crust subducts, raising a volcanic island arc.
   - **Continental vs. Continental Collision (Suturing):** Both crusts fold into a high mountain belt/plateau, relative velocity dampens, and once relative convergence drops below threshold, the two plates **suture (merge)** into a single plate and recompute global Euler poles.
   - **Gap Resolution & Thermal Subsidence:** Exposed mantle forms fresh oceanic crust (`crust_age = 0.0`) at mid-ocean ridge height; older oceanic crust cools and sinks proportionally to `sqrt(crust_age)`.
   - **Supercontinent Rifting:** When a merged continental landmass exceeds an area/age threshold, mantle heat triggers a noise-perturbed rift splitting it into diverging plates (completing the Wilson Cycle).
   - **Volcanic Hotspots:** Fixed mantle plumes leaving aging volcanic island chains on oceanic plates or calderas on continental plates.
4. **Controls:** Play / Pause / Step (+5 Myr) / Freeze & Lock Tectonics, plus live status telemetry (`NNR Active` / `Suturing` / `Rifting`).

### 4.2 Hybrid Manual Overrides (`overrides.rs`)
Never mutate procedural arrays destructively. Store user brush edits in `OverrideLayer`:
- `plate_overrides: HashMap<u32, u16>` (reassign cells to plates)
- `elevation_deltas: Vec<f32>` (additive raise/lower/flatten strokes)
- `country_overrides: HashMap<u32, u16>` (manual border painting)
- `locked_cells: Vec<bool>` (optional mask protecting hand-crafted regions from erosion)

### 4.3 Atmosphere, Ocean Currents & Climate (`climate.rs`)
- **6-Band Prevailing Winds:** Equator, Subtropical Ridges (±30°), Polar Fronts (±60°), with alternating trade winds, westerlies, and polar easterlies.
- **Ocean Gyres:** Trace equatorial westward flow deflecting poleward along eastern coasts (**warm currents**) and returning equatorward along western coasts (**cold currents**).
- **Temperature & Moisture:** Latitude baseline + elevation lapse rate (-6.5°C/km) + coastal current modulation. Advect moisture along prevailing winds, dropping orographic rain on windward mountain slopes and creating **rain shadows** on leeward sides.
- **Biomes:** Classify every land cell into a **Köppen-Geiger** climate zone (`Af, Am, Aw, BWh, BWk, BSh, BSk, Csa, Cfa, Cfb, Dfa, Dfb, Dfc, ET, EF`).

### 4.4 Hydrology, Lakes & Vector Rivers (`hydrology.rs`)
Rivers emerge automatically from elevation and rainfall through a 5-step watershed pipeline:
1. **Depression Filling (Priority-Flood):** Flood inward from ocean cells using a min-heap ordered by elevation so routing elevation has no trapped noise pits. Large deep depressions become **freshwater lakes** (if overflowing to the sea) or **endorheic basins** (if local evaporation exceeds inflow).
2. **Flow Direction (`flow_dir`):** Every land cell points to its steepest downhill neighbor, forming a loop-free drainage tree.
3. **Rainfall-Weighted Accumulation (`flux`):** Sort land cells highest-to-lowest, seed each cell's `flux` with local `rainfall` from `climate.rs`, and accumulate downstream (`flux[downstream] += flux[cell]`).
4. **Valley Carving (Stream Power Erosion):** Apply lightweight hydraulic + thermal erosion (`delta_z ∝ -flux^m * slope^n`) to carve believable valleys, foothills, and floodplains.
5. **Vector River Extraction & Slope-Aware Meandering:** Extract polylines above a `flux` threshold, storing per-segment `flux` for zoom-based tributary LOD and dynamic line width (`sqrt(flux)`). Pin confluence points so tributaries never detach, and modulate Chaikin + perpendicular noise displacement by inverse slope (straight channels in steep mountains, wide meanders on flat plains).

---

## 5. Optional Culture, Era & Political Engine (`political/`)

Runs only when enabled (`World.political = Some(...)`).

### 5.1 Era Presets & Explicit Max Countries Defaults
Switching the **Era Chooser** automatically snaps the **Max Countries** integer slider (`0..=250`) to that era's realistic default count (no vague percentage or "Auto" mode). Users can override the slider manually; if viable habitable land runs out (e.g., an ocean world), generation stops gracefully rather than forcing 1-cell microstates.

| Era Preset | Default Max Countries | Behavior |
| :--- | :--- | :--- |
| **Uninhabited (Physical Only)** | `0` | `World.political = None`; political UI controls inactive |
| **Ancient / Kingdoms** | `60` | Dynastic kingdoms, feudal realms, maritime republics, and borderless nomadic frontiers |
| **Colonial Era** | `90` | Imperial metropoles, overseas colonies/protectorates, and uncolonized frontiers |
| **Modern** | `195` | Full contemporary sovereign state density across habitable land |

### 5.2 Hard Geographic Exclusion: Uninhabited Poles
- **Polar Exclusion Rule:** Both poles (`biome == EF` ice caps and extreme latitudes `|lat| >= 72°`) are **strictly uninhabited** across all eras.
- Polar cells are excluded from capital spawning, city placement, and Dijkstra territory expansion—ensuring polar landmasses remain unclaimed (like Antarctica) even in Modern or Colonial eras.

### 5.3 Cultures, Nomads & Terrain-Affinity States
1. **Cultures (`culture.rs`):** Seed cultural hearths and expand via terrain-affinity Dijkstra *before* states. Assign lifestyle from home biome (`Settled`, `Nomadic`, `Seafaring`). Nomadic regions have low urban density and render with dashed or borderless regional styling in early eras.
2. **Capitals (`borders.rs`):** Seed capitals using **local habitability maxima** (watershed/Poisson spacing) rather than global rank so fertile highland valleys and intermontane plateaus reliably spawn states.
3. **Terrain Archetypes:** Assign each state cost multipliers based on its capital's terrain:
   - `Highland / Alpine`: Low mountain/slope cost (`0.3x`), higher lowland cost — naturally produces alpine states (e.g., Switzerland, Nepal).
   - `Maritime`: Cheap coastal/strait crossing (`0.3x`) — spans archipelagos and straits.
   - `Riverine / Plains`: Cheap flatland/river travel, high mountain penalty — contiguous lowland empires bounded by ridges.
   - `Steppe / Arid`: Low arid penalty, slow across dense mountains — wide interior states.
4. **Controlled Bordergore:** Assemble medieval/feudal kingdoms from sub-national provinces; apply a configurable `Bordergore` slider (`0.0..=1.0`) for occasional non-contiguous provincial exclaves and historic pockets.

### 5.4 Straight Colonial Borders (With Scale Guardrails)
In `Colonial Era` and `Modern` (post-colonial) worlds, select top maritime powers to project across oceans and establish overseas territories. Inside colonized low-density interiors (deserts, steppes, interior basins), partition territories using **parallels, meridians, or great-circle arcs**—subject to three strict guardrails:
1. **Regional Scale Only:** Straight cuts operate within a contested colonial region and respect the `Max Countries` area budget—never slicing half a continent into giant boxes.
2. **Stop at Major Geography:** Every geometric cut terminates when it hits a major river, high mountain range, coastline, or an established settled kingdom.
3. **Hybrid Borders Per Country:** Most former colonies should combine 1–2 straight interior boundaries with natural rivers, ridges, or coastlines on their other sides.

### 5.5 Resolution-Independent Vector Borders (`vectors.rs`)
- Extract all dual-mesh edges between differing `country_id` cells into a **watertight graph** (every border segment connects cleanly from triple-junction/coastline to triple-junction/coastline—no floating gaps or broken segments).
- Pin **triple junctions** (3+ countries meeting) and coastline endpoints so lines never detach.
- Apply geometry refinement based on `BorderOrigin`:
  - `Natural` -> 2–3 passes of **deterministic 3D-noise midpoint displacement** (fractal jitter perpendicular to the edge, decaying in amplitude each pass) followed by 1 light Chaikin pass. Produces organic, non-grid-aligned borders.
  - `Feudal` -> 1–2 passes of midpoint displacement preserving jagged provincial pockets.
  - `Geometric` -> **Zero displacement, zero smoothing** (stays ruler-straight).
- Add a unit test verifying border continuity (no dangling interior endpoints).

### 5.6 Political Styles & Procedural Naming (`styles.rs`, `names.rs`)
- Reference `docs/country_prefixes_and_political_styles_guide.md` as the canonical source for all era prefix pools, geographic qualifiers, and Part 3 stacking rules.
- Every country stores both **`formal_name`** (long prefixed name, e.g., *Federal Republic of Veridia*, *Grand Duchy of Korbel*) and **`short_name`** (e.g., *Veridia*, *Korbel*).
- **Map Label Default:** `Style & Export` includes a **`Country Labels: Long (Formal) | Short`** toggle, **defaulting to `Long (Formal)`** (with automatic multi-line wrapping and priority collision culling so long names fit cleanly over large states and fall back gracefully at low zoom).
- **One-Word Official Names:** ~15–20% of states (especially in `Modern` and select sovereign realms in other eras) use a **single-word official name with no political prefix at all** (e.g., *Veridia*, *Khoros*, *Oron* — mirroring *Canada*, *Japan*, *Hungary*, *Ukraine*).
- **Strict Paired Directional Rule:** `North`/`South`, `East`/`West`, and `Upper`/`Lower` are **never** assigned to an isolated country. They are only generated for **directly bordering sibling states** (sharing a land border or narrow strait) that share the same cultural root name:
  - North–south split (`|Δlat| > |Δlon|`): **`North [Root]`** + **`South [Root]`** (and **`Central [Root]`** only if a third adjacent sibling sits between them).
  - East–west split (`|Δlon| >= |Δlat|`): **`East [Root]`** + **`West [Root]`**.
  - Shared river basin elevation split: **`Upper [Root]`** (upstream/higher) + **`Lower [Root]`** (downstream/coastal).

#### Era-Specific Political Style Pools
- **Ancient / Kingdoms Era:**
  - *Large multi-culture realms:* Empire of, Grand Empire of, Holy Empire of, High Kingdom of, Tsardom of, Khaganate of
  - *Standard realms:* Kingdom of, Realm of, Crown of, Sultanate of, Despotate of, Shogunate of
  - *Small / feudal realms:* Grand Duchy of, Archduchy of, Duchy of, Principality of, Grand Principality of, Petty Kingdom of, County of, County Palatine of, Viscounty of, Barony of, Lordship of, Earldom of, Jarldom of, Emirate of, Beylik of, Voivodeship of, Banate of
  - *Mountain / frontier buffers:* Margraviate of, March of, Wardenship of, Borderlands of, Landgraviate of
  - *Coastal / trade hubs:* Most Serene Republic of, Maritime Republic of, Merchant Republic of, Free City of, Free Imperial City of, League of, Hanse of, Guild-State of
  - *Religious / monastic realms:* Prince-Bishopric of, Prince-Archbishopric of, Prince-Abbey of, Monastic State of, Sovereign Military Order of, Caliphate of, Imamate of, Patriarchate of, Theocracy of
  - *Nomadic / tribal:* Khanate of, Horde of, Confederated Tribes of, United Clans of, Chiefdom of, Paramountcy of, Sheikhdom of, Freeholds of
- **Colonial Era:**
  - *Metropoles:* Empire of, Kingdom of, United Kingdom of, Dual Monarchy of, Crown of, Tsardom of, Sultanate of, Republic of, Maritime Republic of, Commonwealth of
  - *Direct colonies:* Colony of, Crown Colony of, Viceroyalty of, Captaincy General of, Governorate of, General Governorate of, Intendancy of, `[Parent Demonym] [Region]`
  - *Corporate / trade colonies:* Chartered Company of, Chartered Territory of, Charter Colony of, Free Port of
  - *Settler dominions:* Dominion of, Dominion Colony of, United Provinces of, `New [Parent Homeland]`
  - *Indirect rule / vassals:* Protectorate of, Princely State of, Vassal State of, Client State of, Tributary State of, Khedivate of, Pashalik of, Rajahdom / Maharajahdom / Nawabdom of
  - *Uncolonized frontiers:* Kingdom of, Sultanate of, Emirate of, Khanate of, Chiefdom of, Confederated Tribes of, Confederation of, Free State of
- **Modern Era:**
  - *No prefix (one-word official name):* ~15–20%
  - *Constitutional / baseline republics (~40%):* Republic of, Federal Republic of, Federative Republic of, Democratic Republic of, Federal Democratic Republic of, Constitutional Republic of, Parliamentary Republic of, Unitary Republic of, State of
  - *Post-colonial / unions (~15%):* Independent Republic of, Sovereign Republic of, Free Republic of, United Republic of, Plurinational State of, Cooperative Republic of, Commonwealth of, Federation of, Confederation of, United States of, Free State of
  - *Ideological / council (~10%):* People's Republic of, People's Democratic Republic of, Socialist Republic of, Democratic Socialist Republic of, Council Republic of, Union of, Directorate of, Provisional Government of
  - *Surviving monarchies (~10%):* Kingdom of, United Kingdom of, Constitutional Monarchy of, Sultanate of, Emirate of, Principality of, Co-Principality of, Grand Duchy of
  - *Religious / microstates (~10%):* Theocratic Republic of, City-State of, Free City of, Free Territory of, Autonomous Republic of, Special Administrative Region of, Bailiwick of
  - *Modifier Stacking:* Apply `[Prestige/Status] + [Ideological/Structural] + [Base Title] of [Name]` to ~20% of prefixed modern states.
- **Geography-Driven Prefixes (All Eras, Computed from Planet Data):**
  - `Equatorial` / `Boreal` / `Austral` / `Highland` / `Maritime` (latitude band, elevation, or coastline ratio)
  - `Cis-` / `Trans-` (sibling territories separated by a major mountain ridge or river)
  - `The` / `Isle` / `Cape` / `Port` (multi-island archipelagos or single-harbor microstates)

---

## 6. Unified Renderer (`lithosphere-app`)

### 6.1 Camera, Globe <-> Flat Morph & Live Projections
- Camera tracks `(center_lat, center_lon, zoom, tilt)` with smooth inertia.
- **View Mode Switcher (`Auto | Globe | Flat`):**
  - `Auto` (default): `morph_t = 0.0` (3D Globe) for `zoom <= 3.0`, smoothsteps `0.0 -> 1.0` between `zoom 3.0..5.0`, and locks `morph_t = 1.0` (Flat Web Mercator, EPSG:3857) for `zoom >= 5.0`.
  - `Globe`: Always locked to 3D Globe (`morph_t = 0.0`).
  - `Flat`: Always locked to flat 2D (`morph_t = 1.0`), with a **Flat Projection** selector supporting live viewport rendering in **Web Mercator (EPSG:3857)**, **Equirectangular**, **Robinson**, and **Mollweide**.
- Antimeridian triangles are cleanly split in flat mode so no stretched polygons ever cross the viewport.

### 6.2 Visual Modes (All Modes Work in 3D, Flat & Tile Export)
Controlled via a shader uniform enum (0ms instant switch), with smooth shader anti-aliasing (`fwidth(elevation)`) at sea level (`0.0 m`) so coastlines are never pixelated:
1. **Google Maps Style (Default):** Flat light-blue ocean (`#aad3df`), cream land (`#f5f3ef`), soft green vegetation tint (`#d8ead2`) modulated by rainfall/biome, subtle multi-directional hillshade, crisp coastline stroke, clean rivers, and optional political borders.
2. **Topographic Atlas:** Hypsometric elevation color ramp, bathymetry depth bands, stronger hillshade.
3. **Earth-like Satellite:** Biome-blended albedo, polar ice caps, ocean specular lighting, atmospheric Fresnel limb glow (fades out as `morph_t -> 1.0`).
4. **Scientific Data Overlays:** Plate boundaries + velocity vectors, elevation heatmap, wind/ocean currents, rainfall, temperature, Köppen-Geiger climate, and culture map.

### 6.3 Vector Borders, Rivers & Labels
- **Borders & Rivers (`lines.wgsl`):** Rendered as camera-facing screen-space quads expanded in the vertex shader so border width (`~1.5 px`) stays razor-sharp and rivers scale smoothly by `sqrt(flux)` at every zoom level, using the exact same projection/`morph_t` transform as the planet mesh.
- **Vector Labels (`labels.rs`):** Rendered on `egui`'s foreground `Painter` over the viewport:
  - Categories: `Ocean`, `Continent`, `Country` (defaulting to `Long (Formal)` with multi-line wrapping; switchable to `Short`), `River`, `City` (each toggleable).
  - Zoom-based visibility thresholds, far-side globe backface culling (`dot(normal, view_dir) < 0.0` when `morph_t < 1.0`), and priority-sorted 2D bounding-box collision culling.

---

## 7. Project Persistence, Import & Export

### Project File (`.litho`)
- Single self-contained binary file: `[Magic "LITH" | Schema Version u32 | zstd-compressed bincode World]`.
- Preserves seed, current tectonic state, `OverrideLayer`, `Option<PoliticalLayer>`, and camera/style preferences.

### Exports (`export.rs`)
1. **Web Mercator (EPSG:3857) XYZ Slippy Map Tiles:** Generates `tiles/{z}/{x}/{y}.png` (256x256 or 512x512) for any chosen zoom range and active visual mode (compatible with Leaflet, MapLibre, QGIS). Parallelized via `rayon`, with vector borders and rivers rasterized per tile via `tiny-skia`.
2. **2D Map Projections (PNG):** Equirectangular, Web Mercator, Robinson, and Mollweide.
3. **GIS & Heightmaps:** 16-bit grayscale heightmap PNG; **GeoJSON** and **SVG** export for coastlines, rivers, borders, and city/label points.

### Optional Real-Earth / Heightmap Import (`import.rs`, Phase 7)
- Loads external equirectangular GeoTIFF or 16-bit PNG (e.g., NOAA ETOPO 2022) and samples it directly onto `PhysicalPlanet.elevation`. All downstream layers (hydrology, climate, optional borders, Google Maps shader, tile export) work identically on imported worlds.

---

## 8. UX / UI Design System: "Cartographic Neo-Brutalism (Ink & Paper)"

The UI must feel like a tactile, opinionated drafting and cartography studio—never a generic dark-slate developer dashboard.

### Palette & Tactile Styling (`egui::Visuals`)
- **Default Theme (Warm Drafting Paper):**
  - Surface / Rail: `#F6F4EE` | Cards / Floating HUDs: `#FFFFFF` | Inputs: `#FAF9F5`
  - Ink Outlines & Primary Text: `#181A1C` (`1.5px` crisp `egui::Stroke` on panels, cards, inputs, buttons, and HUD pills)
  - Secondary Text: `#5A6068`
  - Accents: Muted cartographic blue `#3A86C8` (white text) for active tabs, rail icons, and toggle states; warm ochre yellow `#F2C14E` (`#181A1C` ink text) strictly for high-priority action triggers (`Play/Pause`, `+5 Myr`, `Randomize`, `Export`).
- **Alternate Theme (Blueprint Dark Ink):**
  - Surface: `#12161E` | Cards: `#1A202C` | Ink Outlines & Text: `#E8EDF5` | Blue: `#4B9CE2` | Ochre: `#F2C14E`.
- **Hard Offset Shadows (`2px 2px 0px`):** Applied *only* to floating viewport HUD pills and primary action buttons. Inner inspector cards stay flat with crisp `1.5px` ink borders.
- **Compact Desktop Proportions:** `5px–6px` corner rounding, tight desktop padding, `JetBrains Mono` / monospace for coordinates, elevation, and Myr telemetry, `Inter` / geometric sans for UI.
- **NO EMOJIS:** Strictly monochrome vector icons (e.g., Lucide/Phosphor) and clean text.

### Layout (85% Viewport, 15% Chrome)
- **Left Stage Rail (48px fixed):** 4 stage icons (`Tectonics`, `Terrain & Climate`, `World & Era`, `Style & Export`) + bottom toggles for `Layout Guides` and `Paper / Blueprint Dark` theme. Clicking the active stage icon collapses/expands the inspector.
- **Collapsible Inspector (276px):** Displays *only* the active stage (4–6 primary controls + collapsed `Advanced` drawer via `egui::CollapsingHeader`). Inputs next to action buttons (`World Seed` + `Randomize`) use flexible widths (`egui::TextEdit::desired_width`) so buttons never clip.
- **Responsive Zero-Overlap Floating HUD:**
  - *Bottom-left:* Cursor telemetry pill (`Coord`, `Elev`, `Biome`, `Formal Polity Name`).
  - *Bottom-center:* Compact Tectonics Playback Bar (`Play/Pause`, `+5 Myr`, elapsed `Myr`, live Wilson-cycle status badge: `NNR Active` / `Suturing` / `Rifting`) — visible *only* in `Tectonics`, auto-stacking cleanly above the bottom HUD row when viewport width `< 1080px`.
  - *Bottom-right:* View switcher (`Auto | Globe | Flat`), zoom readout/buttons, and quick toggles (`Borders`, `Labels`).
- **Zero Frame Drops:** Never run simulation, border generation, or export on the `egui` UI thread. Dispatch jobs to a background worker thread and show a subtle non-blocking progress indicator in the HUD. Expensive sliders (`Max Countries`, `Bordergore`, `Erosion`) must trigger only on `response.drag_stopped()` (or 150ms debounce).

---

## 9. Phased Implementation Roadmap & Agent Guidelines

Build strictly phase-by-phase. **Verify compilation (`cargo check`, `cargo test`) and visual correctness at the end of every phase before starting the next.**

| Phase | Milestone | Acceptance Criteria ("Definition of Done") |
| :--- | :--- | :--- |
| **Phase 1** | **Hello Globe** | Workspace compiles on Win/Linux. `eframe` + `eframe::wgpu` renders a Level-6 icosphere with smooth arcball orbit/zoom, **Ink & Paper** UI shell (rail + collapsible inspector + zero-overlap HUD + Blueprint Dark toggle), and cursor lat/lon raycast telemetry. |
| **Phase 2** | **Globe <-> Flat Projections** | Smooth `zoom`-driven `morph_t` transition in `planet.wgsl` between 3D Globe and Flat Web Mercator (EPSG:3857) with no polar glitches or antimeridian tearing. View mode switcher (`Auto / Globe / Flat`) and live flat projections (Mercator, Equirectangular, Robinson, Mollweide) work. |
| **Phase 3** | **Force-Driven Tectonics** | `tectonics.rs` simulates Ridge Push + Slab Pull under No-Net-Rotation, subduction trenches, mountain uplift, oceanic age cooling, continental suturing, supercontinent rifting, and hotspots on a background thread. Playback bar (`Play/Pause/+5 Myr` + Wilson-cycle status) and **Topographic Atlas** mode run live at 60 FPS. |
| **Phase 4** | **Hybrid Editing, Climate & Rivers** | 3D/2D raycast paint brushes (`OverrideLayer`), 6-band winds, ocean gyres, Köppen biomes, two-pass hydrology (priority-flood lakes, rainfall-weighted river flux, Stream Power erosion, slope-aware vector rivers), Level-7 subdivide option, plus **Satellite** and **Scientific Overlay** modes. |
| **Phase 5** | **Google Maps Mode, Labels & Export** | **Google Maps Style** shader with `fwidth` anti-aliased coastlines, screen-space vector labels (`labels.rs`) with collision culling, `.litho` save/load, 2D projection PNGs, 16-bit heightmap, and parallel **EPSG:3857 XYZ tile exporter**. |
| **Phase 6** | **Cultures, Eras, Styles & Borders** | Optional `PoliticalLayer`, Era Chooser with explicit default country counts (`0/60/90/195`), strict uninhabited poles (`|lat| >= 72°` / `EF`), terrain-affinity Dijkstra, controlled bordergore, regional straight colonial borders, watertight midpoint-displaced vector borders, 3-era political styles + one-word names + paired directional siblings, `Long (Formal)` default labels, and GeoJSON/SVG export. |
| **Phase 7** | **Real-Earth Importer (Optional)** | External equirectangular GeoTIFF / 16-bit heightmap loader (`import.rs`) sampling onto `PhysicalPlanet.elevation` so all Lithosphere modes and tools work on real Earth data. |

### Agent Coding Standards
- Keep `lithosphere-core` 100% deterministic from `World.seed` (always use `ChaCha8Rng::seed_from_u64`, never `thread_rng()`).
- Write unit tests in `lithosphere-core` for icosphere topology (Euler characteristic `V - E + F = 2`), Mercator projection round-trips, NNR angular momentum conservation, uninhabited polar exclusion, watertight border continuity (no dangling interior endpoints), and strict paired directional naming.
- Comment all WGSL shaders and `wgpu` pipeline setup clearly—the project owner is learning Rust and `wgpu`.