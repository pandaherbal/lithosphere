//! Stage 2 Inspector: Hybrid Paint Brushes (`OverrideLayer`), Climate, Two-Pass Hydrology
//! (lakes, erosion, meandering vector rivers), and optional Level-7 high-res subdivision.

use crate::app::LithosphereApp;
use crate::ui::{ThemePalette, inspector_card, ochre_action_button, toggle_chip};
use eframe::egui;
use lithosphere_core::PaintBrushTool;

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: Non-Destructive Hybrid Paint Brushes (Section 4.2).
    inspector_card(ui, palette, "Hybrid Terrain Brushes", |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::new(5.0, 5.0);
            for tool in PaintBrushTool::ALL {
                if toggle_chip(ui, palette, tool.label(), app.brush_tool == tool).clicked() {
                    app.brush_tool = tool;
                }
            }
        });

        if app.brush_tool.is_paint_mode() {
            ui.add_space(6.0);
            ui.label("Brush Radius");
            ui.add(
                egui::Slider::new(&mut app.brush_radius_deg, 1.5..=18.0)
                    .fixed_decimals(1)
                    .suffix(" deg"),
            );

            ui.add_space(3.0);
            ui.label("Brush Strength");
            ui.add(egui::Slider::new(&mut app.brush_strength, 0.1..=1.0).fixed_decimals(2));

            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Left-drag: Paint  |  Right-drag: Orbit/Pan  |  Esc: Navigate")
                    .size(10.0)
                    .color(palette.secondary_text),
            );
        }

        let edited = app.world.overrides.edited_cell_count();
        let locked = app.world.overrides.locked_cell_count();
        if edited > 0 || locked > 0 {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{edited} edited · {locked} locked"))
                        .monospace()
                        .size(10.5)
                        .color(palette.secondary_text),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if toggle_chip(ui, palette, "Clear", false)
                        .on_hover_text("Reset all manual terrain overrides & erosion locks")
                        .clicked()
                    {
                        app.clear_terrain_overrides();
                    }
                });
            });
        }
    });

    ui.add_space(8.0);

    // Card 2: Climate & Two-Pass Hydrology (expensive sliders run on `drag_stopped()` — Section 8).
    inspector_card(ui, palette, "Climate & Hydrology", |ui| {
        ui.label("Atmospheric Moisture");
        let moist_resp = ui.add(
            egui::Slider::new(&mut app.moisture_setting, 0.5..=1.5).fixed_decimals(2),
        );
        if moist_resp.drag_stopped() {
            app.rebuild_surface_climate_hydrology();
        }

        ui.add_space(4.0);
        ui.label("Stream Power Erosion");
        let erod_resp = ui.add(
            egui::Slider::new(&mut app.erosion_setting, 0.0..=1.0).fixed_decimals(2),
        );
        if erod_resp.drag_stopped() {
            app.rebuild_surface_climate_hydrology();
        }

        ui.add_space(4.0);
        ui.label("Sea Level Offset");
        let sea_resp = ui.add(
            egui::Slider::new(&mut app.sea_level_offset_m, -1000.0..=1000.0)
                .fixed_decimals(0)
                .suffix(" m"),
        );
        if sea_resp.drag_stopped() {
            app.rebuild_surface_climate_hydrology();
        }

        ui.add_space(6.0);
        ui.checkbox(&mut app.show_rivers, "Render Vector Rivers");

        ui.add_space(6.0);
        if toggle_chip(ui, palette, "Reset to Default", false)
            .on_hover_text("Restore default moisture (1.00), erosion (0.45), sea level (0 m) & brush settings")
            .clicked()
        {
            app.reset_climate_hydrology_to_default();
        }
    });

    ui.add_space(8.0);

    // Card 3: Progressive High-Resolution Subdivision (L7 live -> L8 High-Res -> L9 Finalize).
    inspector_card(ui, palette, "Mesh Resolution", |ui| {
        let level = app.world.physical.level;
        let verts = app.world.physical.positions.len();
        let spacing_km = match level {
            0..=5 => 210,
            6 => 104,
            7 => 52,
            8 => 26,
            _ => 13,
        };
        let verts_label = if verts >= 1_000_000 {
            format!("{:.2}M verts", verts as f32 / 1_000_000.0)
        } else {
            format!("{}k verts", verts / 1000)
        };
        ui.label(
            egui::RichText::new(format!("Active: Level {level} ({verts_label} · ~{spacing_km} km)"))
                .monospace()
                .size(11.0)
                .color(palette.ink),
        );

        ui.add_space(5.0);
        if level < 8 {
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if ochre_action_button(ui, palette, "Subdivide to High-Res (L8 · 655k)")
                    .on_hover_text(
                        "Freezes tectonics and subdivides to 655,362 vertices (~26 km spacing) \
                         for crisp coastlines and detailed lakes while preserving your rivers",
                    )
                    .clicked()
                {
                    app.subdivide_to_high_res();
                }
            });
        } else if level == 8 {
            ui.label(
                egui::RichText::new("High-Res Level 8 active (tectonics frozen).")
                    .size(11.0)
                    .color(palette.blue),
            );
            ui.add_space(4.0);
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if ochre_action_button(ui, palette, "Finalize Ultra-Res (L9 · 2.6M)")
                    .on_hover_text(
                        "Final export resolution: 2,621,442 vertices (~13 km spacing). \
                         Uses ~2 GB RAM and takes ~5 seconds — best used when ready to export.",
                    )
                    .clicked()
                {
                    app.subdivide_to_high_res();
                }
            });
        } else {
            ui.label(
                egui::RichText::new("Finalize Level 9 active (2.62M vertices, tectonics frozen).")
                    .size(11.0)
                    .color(palette.blue),
            );
        }
    });

    ui.add_space(8.0);

    // Collapsed Advanced Drawer.
    egui::CollapsingHeader::new(
        egui::RichText::new("Advanced & Watershed Stats")
            .size(12.0)
            .strong()
            .color(palette.ink),
    )
    .default_open(false)
    .show(ui, |ui| {
        inspector_card(ui, palette, "Hydrology & Climate", |ui| {
            let river_count = app.world.hydrology.rivers.len();
            let lake_cells = app
                .world
                .hydrology
                .is_lake
                .iter()
                .filter(|&&l| l)
                .count();
            let avg_rain = if app.world.physical.rainfall.is_empty() {
                0.0
            } else {
                app.world.physical.rainfall.iter().sum::<f32>()
                    / app.world.physical.rainfall.len() as f32
            };

            metric_row(ui, palette, "Vector Rivers", &format!("{river_count}"));
            metric_row(ui, palette, "Inland Lake Cells", &format!("{lake_cells}"));
            metric_row(ui, palette, "Mean Rainfall", &format!("{avg_rain:.0} mm/yr"));
            ui.add_space(4.0);
            if toggle_chip(ui, palette, "Recompute Climate & Rivers", false).clicked() {
                app.rebuild_surface_climate_hydrology();
            }
        });
    });
}

fn metric_row(ui: &mut egui::Ui, palette: ThemePalette, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(11.0).color(palette.secondary_text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .monospace()
                    .size(11.0)
                    .strong()
                    .color(palette.ink),
            );
        });
    });
}
