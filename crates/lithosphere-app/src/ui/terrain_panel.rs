//! Workspace 2 (`Sculpt`) and Workspace 3 (`Climate`):
//! Cleanly separated so sculpting brushes and climate/river controls each have a focused home.

use crate::app::{LithosphereApp, ScientificOverlay, VisualMode};
use crate::ui::{ThemePalette, inspector_card, metric_row, ochre_action_button, toggle_chip};
use eframe::egui;
use lithosphere_core::PaintBrushTool;

/// Workspace 2: Interactive Non-Destructive Terrain Sculpting (`OverrideLayer`).
pub fn show_sculpt(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: Brush Mode Selector
    inspector_card(ui, palette, "Brush Tool", |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::new(5.0, 5.0);
            for tool in PaintBrushTool::ALL {
                if toggle_chip(ui, palette, tool.label(), app.brush_tool == tool).clicked() {
                    app.brush_tool = tool;
                }
            }
        });

        ui.add_space(6.0);
        let hint = match app.brush_tool {
            PaintBrushTool::Navigate => {
                "Camera navigation mode. Left-drag orbits or pans; pick a brush above to sculpt."
            }
            PaintBrushTool::Raise => {
                "Lifts land and builds mountain ridges. Left-drag paints; right-drag orbits."
            }
            PaintBrushTool::Lower => {
                "Carves valleys, seas, and ocean basins. Left-drag paints; right-drag orbits."
            }
            PaintBrushTool::Flatten => {
                "Levels terrain toward the elevation where your stroke begins (great for plateaus)."
            }
            PaintBrushTool::Smooth => {
                "Softens jagged slopes and sharp elevation transitions."
            }
            PaintBrushTool::LockRegion => {
                "Protects hand-crafted cells from hydraulic erosion during climate rebuilds."
            }
            PaintBrushTool::UnlockRegion => {
                "Removes erosion protection from locked cells."
            }
        };
        ui.label(
            egui::RichText::new(hint)
                .size(10.5)
                .color(palette.secondary_text),
        );
    });

    ui.add_space(8.0);

    // Card 2: Brush Settings
    inspector_card(ui, palette, "Brush Settings", |ui| {
        let painting = app.brush_tool.is_paint_mode();
        ui.add_enabled_ui(painting, |ui| {
            ui.label("Radius");
            ui.add(
                egui::Slider::new(&mut app.brush_radius_deg, 1.5..=18.0)
                    .fixed_decimals(1)
                    .suffix(" deg"),
            );

            ui.add_space(4.0);
            ui.label("Strength");
            ui.add(egui::Slider::new(&mut app.brush_strength, 0.1..=1.0).fixed_decimals(2));
        });

        if painting {
            ui.add_space(6.0);
            if toggle_chip(ui, palette, "Return to Navigate (Esc)", false).clicked() {
                app.brush_tool = PaintBrushTool::Navigate;
            }
        }
    });

    ui.add_space(8.0);

    // Card 3: Surgical Sawtooth Coastline & Ridge Polish (non-destructive Taubin pass)
    inspector_card(ui, palette, "Coastline & Ridge Polish", |ui| {
        ui.label(
            egui::RichText::new(
                "Detects and smooths only 60° sawtooth zigzags and sheer coastal cliffs without shrinking islands or touching flat land.",
            )
            .size(10.5)
            .color(palette.secondary_text),
        );
        ui.add_space(6.0);
        ui.add_enabled_ui(!app.worker_busy, |ui| {
            if ochre_action_button(ui, palette, "Smooth Sawtooth")
                .on_hover_text(
                    "Applies volume-preserving Taubin smoothing strictly to sawtooth coastlines & sharp ridges (repeatable, non-destructive)",
                )
                .clicked()
            {
                app.smooth_sawtooth_coastlines();
            }
        });
    });

    ui.add_space(8.0);

    // Card 4: Non-Destructive Override Layer Summary
    inspector_card(ui, palette, "Manual Overrides", |ui| {
        let edited = app.world.overrides.edited_cell_count();
        let locked = app.world.overrides.locked_cell_count();

        metric_row(ui, palette, "Edited Cells", &format!("{edited}"));
        metric_row(ui, palette, "Erosion-Locked Cells", &format!("{locked}"));

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "Sculpt edits are stored in a non-destructive layer. Climate and rivers update automatically when you release a stroke.",
            )
            .size(10.5)
            .color(palette.secondary_text),
        );

        if edited > 0 || locked > 0 {
            ui.add_space(6.0);
            if toggle_chip(ui, palette, "Clear All Sculpt Edits", false)
                .on_hover_text("Reset all manual terrain overrides & erosion locks")
                .clicked()
            {
                app.clear_terrain_overrides();
            }
        }
    });
}

/// Workspace 3: Atmosphere, Sea Level, Biomes & Two-Pass Hydrology.
pub fn show_climate(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: Climate & Hydrology Parameters
    inspector_card(ui, palette, "Climate & Water", |ui| {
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
        if sea_resp.drag_stopped() || (sea_resp.changed() && !sea_resp.dragged()) {
            app.rebuild_surface_climate_hydrology();
        }

        ui.add_space(4.0);
        ui.label("Max Lake Size (Earth Scale)");
        let lake_resp = ui
            .add(
                egui::Slider::new(&mut app.max_lake_scale_setting, 0.25..=2.0)
                    .fixed_decimals(2)
                    .suffix("x"),
            )
            .on_hover_text(
                "1.00x = Earth scale (Freshwater ≤ ~82k km² Lake Superior; Inland Sea ≤ ~371k km² Caspian)",
            );
        if lake_resp.drag_stopped() || (lake_resp.changed() && !lake_resp.dragged()) {
            app.rebuild_surface_climate_hydrology();
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if toggle_chip(ui, palette, "Recompute", false)
                .on_hover_text("Re-run climate simulation, lakes, erosion, and vector rivers")
                .clicked()
            {
                app.rebuild_surface_climate_hydrology();
            }
            if toggle_chip(ui, palette, "Reset Defaults", false)
                .on_hover_text("Restore default moisture (1.00), erosion (0.45), and sea level (0 m)")
                .clicked()
            {
                app.reset_climate_hydrology_to_default();
            }
        });
    });

    ui.add_space(8.0);

    // Card 2: Quick Climate Data Previews (1-click shortcut to relevant Scientific Data layers)
    inspector_card(ui, palette, "Inspect Climate Layers", |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::new(5.0, 5.0);
            for (label, overlay) in [
                ("Biomes", ScientificOverlay::KoppenClimate),
                ("Rainfall", ScientificOverlay::Rainfall),
                ("Temp", ScientificOverlay::Temperature),
                ("Winds", ScientificOverlay::WindsAndCurrents),
                ("Basins", ScientificOverlay::Watersheds),
                ("Elevation", ScientificOverlay::ElevationHeatmap),
            ] {
                let active = app.visual_mode == VisualMode::Scientific
                    && app.scientific_overlay == overlay;
                if toggle_chip(ui, palette, label, active)
                    .on_hover_text(overlay.label())
                    .clicked()
                {
                    if active {
                        app.visual_mode = VisualMode::Satellite;
                    } else {
                        app.visual_mode = VisualMode::Scientific;
                        app.scientific_overlay = overlay;
                    }
                }
            }
        });

        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("Click an active layer again to return to Satellite view.")
                .size(10.0)
                .color(palette.secondary_text),
        );
    });

    ui.add_space(8.0);

    // Card 3: Watershed & Climate Diagnostics
    inspector_card(ui, palette, "Watershed Stats", |ui| {
        let river_count = app.world.hydrology.rivers.len();
        let lake_cells = app
            .world
            .hydrology
            .is_lake
            .iter()
            .filter(|&&l| l)
            .count();
        let playa_cells = app
            .world
            .hydrology
            .lake_kind
            .iter()
            .filter(|&&k| k == lithosphere_core::LakeKind::Playa)
            .count();
        let avg_rain = if app.world.physical.rainfall.is_empty() {
            0.0
        } else {
            app.world.physical.rainfall.iter().sum::<f32>()
                / app.world.physical.rainfall.len() as f32
        };

        metric_row(ui, palette, "Vector Rivers", &format!("{river_count}"));
        metric_row(ui, palette, "Inland Lake Cells", &format!("{lake_cells}"));
        if playa_cells > 0 {
            metric_row(ui, palette, "Salt Flat / Playa", &format!("{playa_cells}"));
        }
        metric_row(ui, palette, "Mean Rainfall", &format!("{avg_rain:.0} mm/yr"));
    });
}
