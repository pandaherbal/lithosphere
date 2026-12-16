//! Workspace 4 (`Export`): Map Label Categories, 2D Projection PNG, 16-Bit Heightmap,
//! and Parallel EPSG:3857 XYZ Slippy Tiles.
//!
//! Global Project Open/Save, Map Style, Overlays, and Theme live in the Top Studio Bar,
//! and View Mode / Flat Projections live in the Bottom-Right HUD — zero duplication!

use crate::app::LithosphereApp;
use crate::ui::{ThemePalette, inspector_card, metric_row, ochre_action_button, toggle_chip};
use eframe::egui;
use lithosphere_core::count_xyz_tiles;

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: Map Label Categories
    inspector_card(ui, palette, "Map Labels", |ui| {
        ui.checkbox(&mut app.show_labels, "Show Map Labels");
        ui.add_enabled_ui(app.show_labels, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut app.label_visibility.oceans, "Oceans");
                ui.checkbox(&mut app.label_visibility.continents, "Continents");
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut app.label_visibility.seas_and_lakes, "Seas & Lakes");
                ui.checkbox(&mut app.label_visibility.rivers, "Rivers");
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut app.label_visibility.volcanoes, "Volcanoes");
                ui.checkbox(&mut app.label_visibility.mountain_ranges, "Mountains");
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut app.label_visibility.deserts_and_plateaus, "Deserts");
                ui.checkbox(&mut app.label_visibility.bays_and_straits, "Bays/Straits");
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut app.label_visibility.islands_and_peninsulas, "Islands/Peninsulas");
            });
        });
    });

    ui.add_space(8.0);

    // Card 2: Export 2D Projection PNG
    let frame_suffix = if app.flat_central_meridian_rad.abs() > 1e-4 {
        format!(
            " · Frame {}",
            LithosphereApp::format_central_meridian(app.flat_central_meridian_rad)
        )
    } else {
        String::new()
    };
    inspector_card(ui, palette, "Export 2D Map (PNG)", |ui| {
        ui.label(
            egui::RichText::new(format!(
                "Uses active style ({}) & projection ({}){}",
                app.visual_mode.short_label(),
                app.flat_projection.short_label(),
                frame_suffix
            ))
            .size(10.5)
            .color(palette.secondary_text),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if toggle_chip(ui, palette, "2048px", app.export_png_width == 2048).clicked() {
                app.export_png_width = 2048;
            }
            if toggle_chip(ui, palette, "4096px", app.export_png_width == 4096).clicked() {
                app.export_png_width = 4096;
            }
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if ochre_action_button(ui, palette, "Export PNG")
                    .on_hover_text("Export full-world PNG in active Flat Projection & Visual Mode")
                    .clicked()
                {
                    app.export_projection_png_dialog();
                }
            });
        });
    });

    ui.add_space(8.0);

    // Card 2b: Export Layered Outline / Custom B&W or Blue-White PNG
    inspector_card(ui, palette, "Layered Outline / Atlas (PNG)", |ui| {
        ui.label(
            egui::RichText::new(format!(
                "B&W or Blue/White base + selectable layers · {} · Sea {:+.0} m{}",
                app.flat_projection.short_label(),
                app.sea_level_offset_m,
                frame_suffix
            ))
            .size(10.5)
            .color(palette.secondary_text),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for w in [2048u32, 4096, 8192] {
                if toggle_chip(ui, palette, &format!("{w}px"), app.export_outline_width == w)
                    .clicked()
                {
                    app.export_outline_width = w;
                }
            }
        });
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("Elevation Overlay")
                .size(10.0)
                .color(palette.secondary_text),
        );
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::new(4.0, 4.0);
            for mode in lithosphere_core::OutlineElevationMode::ALL {
                if toggle_chip(
                    ui,
                    palette,
                    mode.short_label(),
                    app.export_outline_layers.elevation_mode == mode,
                )
                .clicked()
                {
                    app.export_outline_layers.elevation_mode = mode;
                }
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.export_outline_layers.fill_water_blue, "Blue Water");
            ui.checkbox(&mut app.export_outline_layers.bathymetry_bands, "Bathymetry");
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.export_outline_layers.coastlines, "Coastlines");
            ui.checkbox(&mut app.export_outline_layers.lakes, "Lakes");
            ui.checkbox(&mut app.export_outline_rivers, "Rivers");
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.export_outline_layers.watershed_divides, "Divides");
            ui.checkbox(&mut app.export_outline_layers.plate_boundaries, "Plates");
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.export_outline_layers.graticule, "Grid");
            ui.checkbox(&mut app.export_outline_layers.volcanoes, "Volcanoes");
        });
        ui.add_space(4.0);
        ui.add_enabled_ui(!app.worker_busy, |ui| {
            if ochre_action_button(ui, palette, "Export Layered PNG")
                .on_hover_text(
                    "Export high-res B&W or Blue/White PNG with your chosen elevation and feature layers",
                )
                .clicked()
            {
                app.export_blank_outline_dialog();
            }
        });
    });

    ui.add_space(8.0);

    // Card 2c: Export Vector Atlas (SVG) & GIS (GeoJSON)
    inspector_card(ui, palette, "Export Vector (SVG / GeoJSON)", |ui| {
        ui.label(
            egui::RichText::new(
                "Layered SVG for Illustrator/Inkscape & WGS84 GeoJSON for QGIS/MapLibre",
            )
            .size(10.5)
            .color(palette.secondary_text),
        );
        ui.add_space(4.0);
        ui.add_enabled_ui(!app.worker_busy, |ui| {
            ui.horizontal(|ui| {
                if ochre_action_button(ui, palette, "Export SVG")
                    .on_hover_text("Export layered vector SVG (coastlines, lakes, rivers, labels)")
                    .clicked()
                {
                    app.export_vector_svg_dialog();
                }
                if toggle_chip(ui, palette, "Export GeoJSON", false)
                    .on_hover_text("Export RFC 7946 GeoJSON FeatureCollection for GIS")
                    .clicked()
                {
                    app.export_geojson_dialog();
                }
            });
        });
    });

    ui.add_space(8.0);

    // Card 3: Export 16-Bit Grayscale Heightmap
    inspector_card(ui, palette, "Export Heightmap (16-Bit PNG)", |ui| {
        ui.label(
            egui::RichText::new("Lossless equirectangular elevation (-11 km .. +9 km)")
                .size(10.5)
                .color(palette.secondary_text),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if toggle_chip(ui, palette, "2048px", app.export_heightmap_width == 2048).clicked() {
                app.export_heightmap_width = 2048;
            }
            if toggle_chip(ui, palette, "4096px", app.export_heightmap_width == 4096).clicked() {
                app.export_heightmap_width = 4096;
            }
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if toggle_chip(ui, palette, "Export", false)
                    .on_hover_text("Export lossless 16-bit grayscale heightmap PNG")
                    .clicked()
                {
                    app.export_heightmap_dialog();
                }
            });
        });
    });

    ui.add_space(8.0);

    // Card 4: Export Web Mercator XYZ Slippy Tiles
    inspector_card(ui, palette, "Export Slippy Tiles (EPSG:3857)", |ui| {
        ui.label(
            egui::RichText::new("Compatible with Leaflet, MapLibre & QGIS")
                .size(10.5)
                .color(palette.secondary_text),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for z in [2u8, 3, 4, 5] {
                if toggle_chip(ui, palette, &format!("z0..{z}"), app.export_tile_max_zoom == z)
                    .clicked()
                {
                    app.export_tile_max_zoom = z;
                }
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if toggle_chip(ui, palette, "256px", app.export_tile_size == 256).clicked() {
                app.export_tile_size = 256;
            }
            if toggle_chip(ui, palette, "512px", app.export_tile_size == 512).clicked() {
                app.export_tile_size = 512;
            }
            let total_tiles = count_xyz_tiles(0, app.export_tile_max_zoom);
            ui.label(
                egui::RichText::new(format!("{total_tiles} tiles"))
                    .monospace()
                    .size(10.5)
                    .color(palette.secondary_text),
            );
        });
        ui.add_space(5.0);
        ui.add_enabled_ui(!app.worker_busy, |ui| {
            if ochre_action_button(ui, palette, "Export XYZ Tiles...")
                .on_hover_text("Export slippy map tiles ({z}/{x}/{y}.png)")
                .clicked()
            {
                app.export_xyz_tiles_dialog();
            }
        });
    });

    ui.add_space(8.0);

    // Collapsed Advanced & Studio Reset
    egui::CollapsingHeader::new(
        egui::RichText::new("Advanced & Camera Telemetry")
            .size(11.5)
            .strong()
            .color(palette.ink),
    )
    .default_open(false)
    .show(ui, |ui| {
        inspector_card(ui, palette, "Camera & Viewport", |ui| {
            let morph_t = app.camera.morph_t(app.view_mode);
            metric_row(
                ui,
                palette,
                "Center",
                &format!(
                    "{:.1}°, {:.1}°",
                    app.camera.center_lat.to_degrees(),
                    app.camera.center_lon.to_degrees()
                ),
            );
            metric_row(
                ui,
                palette,
                "Zoom / Morph",
                &format!("{:.2}x / {:.2}", app.camera.zoom, morph_t),
            );
            metric_row(
                ui,
                palette,
                "Mesh Level",
                &format!("L{}", app.world.physical.level),
            );
            metric_row(
                ui,
                palette,
                "Active Labels",
                &format!("{}", app.world.labels.len()),
            );

            ui.add_space(6.0);
            if toggle_chip(ui, palette, "Reset View & Style Defaults", false)
                .on_hover_text(
                    "Restore default projection, Earth-like Satellite style, labels, guides & Paper theme",
                )
                .clicked()
            {
                app.reset_style_settings_to_default(ui.ctx());
            }
        });

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("Coming in Phase 6: Cultures, Political Borders & GeoJSON/SVG vector export.")
                .size(10.0)
                .color(palette.secondary_text),
        );
    });
}
