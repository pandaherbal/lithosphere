//! Stage 4 Inspector: Visual Style, Vector Labels, `.litho` Project Persistence & Map/Tile Export.

use crate::app::{
    CountryLabelMode, LithosphereApp, ScientificOverlay, ThemeMode, ViewMode, VisualMode,
};
use crate::ui::{ThemePalette, apply_theme, inspector_card, ochre_action_button, phase_badge, toggle_chip};
use eframe::egui;
use lithosphere_core::{FlatProjection, count_xyz_tiles};

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: Project Save & Load (`.litho`, Phase 5)
    inspector_card(ui, palette, "Project (.litho)", |ui| {
        ui.add_enabled_ui(!app.worker_busy, |ui| {
            ui.horizontal(|ui| {
                if ochre_action_button(ui, palette, "Save .litho")
                    .on_hover_text("Save world, brush overrides, climate, rivers & camera to .litho")
                    .clicked()
                {
                    app.save_project_dialog();
                }
                if toggle_chip(ui, palette, "Open .litho", false)
                    .on_hover_text("Load an existing Lithosphere .litho project file")
                    .clicked()
                {
                    app.load_project_dialog();
                }
            });
        });
    });

    ui.add_space(8.0);

    // Card 2: Projection & View Mode
    inspector_card(ui, palette, "Projection & View", |ui| {
        ui.label("View Mode");
        ui.horizontal(|ui| {
            for mode in [ViewMode::Auto, ViewMode::Globe, ViewMode::Flat] {
                if toggle_chip(ui, palette, mode.label(), app.view_mode == mode).clicked() {
                    app.set_view_mode(mode);
                }
            }
        });

        ui.add_space(6.0);
        ui.label("Flat Projection");
        for proj in FlatProjection::ALL {
            let active = app.flat_projection == proj;
            if ui
                .add_sized(
                    [ui.available_width(), 23.0],
                    egui::Button::new(
                        egui::RichText::new(proj.label())
                            .size(11.5)
                            .color(if active { egui::Color32::WHITE } else { palette.ink }),
                    )
                    .fill(if active { palette.blue } else { palette.input })
                    .stroke(palette.ink_stroke())
                    .corner_radius(egui::CornerRadius::same(5)),
                )
                .clicked()
            {
                app.set_flat_projection(proj);
                if app.view_mode != ViewMode::Flat {
                    app.set_view_mode(ViewMode::Flat);
                }
            }
        }
    });

    ui.add_space(8.0);

    // Card 3: Cartographic Style
    inspector_card(ui, palette, "Cartographic Style", |ui| {
        ui.label("Visual Mode");
        for mode in VisualMode::ALL {
            let active = app.visual_mode == mode;
            if ui
                .add_sized(
                    [ui.available_width(), 24.0],
                    egui::Button::new(
                        egui::RichText::new(mode.label())
                            .size(11.5)
                            .color(if active { egui::Color32::WHITE } else { palette.ink }),
                    )
                    .fill(if active { palette.blue } else { palette.input })
                    .stroke(palette.ink_stroke())
                    .corner_radius(egui::CornerRadius::same(5)),
                )
                .clicked()
            {
                app.visual_mode = mode;
            }
        }

        if app.visual_mode == VisualMode::Scientific {
            ui.add_space(6.0);
            ui.label("Scientific Data Layer");
            for overlay in ScientificOverlay::ALL {
                let active = app.scientific_overlay == overlay;
                if ui
                    .add_sized(
                        [ui.available_width(), 22.0],
                        egui::Button::new(
                            egui::RichText::new(overlay.label())
                                .size(11.0)
                                .color(if active { egui::Color32::WHITE } else { palette.ink }),
                        )
                        .fill(if active { palette.blue } else { palette.input })
                        .stroke(palette.ink_stroke())
                        .corner_radius(egui::CornerRadius::same(5)),
                    )
                    .clicked()
                {
                    app.scientific_overlay = overlay;
                }
            }
        }
    });

    ui.add_space(8.0);

    // Card 4: Screen-Space Vector Labels (Phase 5)
    inspector_card(ui, palette, "Vector Labels", |ui| {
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
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Country Names")
                    .size(11.0)
                    .color(palette.secondary_text),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                phase_badge(ui, palette, "Phase 6");
            });
        });
        ui.horizontal(|ui| {
            if toggle_chip(
                ui,
                palette,
                "Long (Formal)",
                app.country_label_mode == CountryLabelMode::LongFormal,
            )
            .clicked()
            {
                app.country_label_mode = CountryLabelMode::LongFormal;
            }
            if toggle_chip(
                ui,
                palette,
                "Short",
                app.country_label_mode == CountryLabelMode::Short,
            )
            .clicked()
            {
                app.country_label_mode = CountryLabelMode::Short;
            }
        });
    });

    ui.add_space(8.0);

    // Card 5: Export (2D Projection PNG, 16-Bit Heightmap, Parallel EPSG:3857 XYZ Tiles)
    inspector_card(ui, palette, "Export Map & Tiles", |ui| {
        ui.label(
            egui::RichText::new("2D Projection PNG (uses active projection & style)")
                .size(10.5)
                .color(palette.secondary_text),
        );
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

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("16-Bit Grayscale Heightmap (Equirectangular)")
                .size(10.5)
                .color(palette.secondary_text),
        );
        ui.horizontal(|ui| {
            if toggle_chip(ui, palette, "2048px", app.export_heightmap_width == 2048).clicked() {
                app.export_heightmap_width = 2048;
            }
            if toggle_chip(ui, palette, "4096px", app.export_heightmap_width == 4096).clicked() {
                app.export_heightmap_width = 4096;
            }
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if toggle_chip(ui, palette, "Heightmap", false)
                    .on_hover_text("Export lossless 16-bit grayscale heightmap PNG (-11km..+9km)")
                    .clicked()
                {
                    app.export_heightmap_dialog();
                }
            });
        });

        ui.add_space(8.0);
        ui.label(
            egui::RichText::new("Web Mercator XYZ Slippy Tiles (EPSG:3857)")
                .size(10.5)
                .color(palette.secondary_text),
        );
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
        ui.add_space(4.0);
        ui.add_enabled_ui(!app.worker_busy, |ui| {
            if ochre_action_button(ui, palette, "Export XYZ Tiles...")
                .on_hover_text("Export Leaflet / MapLibre / QGIS slippy tiles ({z}/{x}/{y}.png)")
                .clicked()
            {
                app.export_xyz_tiles_dialog();
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("GeoJSON & SVG Vectors")
                    .size(10.5)
                    .color(palette.secondary_text),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                phase_badge(ui, palette, "Phase 6");
            });
        });
    });

    ui.add_space(8.0);

    // Card 6: Studio Theme, Guides & Reset Defaults
    inspector_card(ui, palette, "Studio Theme & Guides", |ui| {
        ui.horizontal(|ui| {
            if toggle_chip(ui, palette, "Drafting Paper", app.theme == ThemeMode::Paper).clicked() {
                app.theme = ThemeMode::Paper;
                apply_theme(ui.ctx(), app.theme);
            }
            if toggle_chip(
                ui,
                palette,
                "Blueprint Dark",
                app.theme == ThemeMode::BlueprintDark,
            )
            .clicked()
            {
                app.theme = ThemeMode::BlueprintDark;
                apply_theme(ui.ctx(), app.theme);
            }
        });

        ui.add_space(4.0);
        ui.checkbox(&mut app.show_rivers, "Vector Rivers");
        ui.checkbox(&mut app.show_graticule, "Cartographic Graticule");
        ui.checkbox(&mut app.show_plate_boundaries, "Tectonic Plate Boundaries");
        ui.checkbox(&mut app.show_layout_guides, "Layout Guides (+/-72 deg)");

        ui.add_space(6.0);
        if toggle_chip(ui, palette, "Reset to Default", false)
            .on_hover_text("Restore default projection, Google Maps style, labels, guides & Paper theme")
            .clicked()
        {
            app.reset_style_settings_to_default(ui.ctx());
        }
    });

    ui.add_space(8.0);

    egui::CollapsingHeader::new(
        egui::RichText::new("Advanced")
            .size(12.0)
            .strong()
            .color(palette.ink),
    )
    .default_open(false)
    .show(ui, |ui| {
        inspector_card(ui, palette, "Camera & Labels Telemetry", |ui| {
            let morph_t = app.camera.morph_t(app.view_mode);
            ui.label(
                egui::RichText::new(format!(
                    "Center: {:.2} deg, {:.2} deg\nZoom: {:.2}x  Morph: {:.2}\nDistance: {:.2} R\nActive Labels: {}",
                    app.camera.center_lat.to_degrees(),
                    app.camera.center_lon.to_degrees(),
                    app.camera.zoom,
                    morph_t,
                    app.camera.distance(),
                    app.world.labels.len(),
                ))
                .monospace()
                .size(11.0)
                .color(palette.secondary_text),
            );
        });
    });
}
