//! Stage 2 Inspector: Terrain, Climate & Hydrology panel (Phase 4 controls shell).

use crate::app::LithosphereApp;
use crate::ui::{ThemePalette, inspector_card, phase_badge};
use eframe::egui;

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    inspector_card(ui, palette, "Surface & Climate", |ui| {
        ui.horizontal(|ui| {
            ui.label("Atmospheric Moisture");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                phase_badge(ui, palette, "Phase 4");
            });
        });
        ui.add(egui::Slider::new(&mut app.moisture_setting, 0.5..=1.5).fixed_decimals(2));

        ui.add_space(4.0);
        ui.label("Hydraulic Erosion");
        ui.add(egui::Slider::new(&mut app.erosion_setting, 0.0..=1.0).fixed_decimals(2));

        ui.add_space(4.0);
        ui.label("Sea Level Offset");
        ui.add(
            egui::Slider::new(&mut app.sea_level_offset_m, -1000.0..=1000.0)
                .fixed_decimals(0)
                .suffix(" m"),
        );
    });

    ui.add_space(8.0);

    inspector_card(ui, palette, "Drafting Inspection", |ui| {
        ui.checkbox(&mut app.show_graticule, "Show Lat / Lon Graticule");
        ui.checkbox(&mut app.show_layout_guides, "Show 5 deg Layout Guides & Polar Ring");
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
        inspector_card(ui, palette, "Hydrology & Resolution", |ui| {
            ui.label(
                egui::RichText::new(
                    "Two-pass priority-flood hydrology, Koppen-Geiger biomes, and optional \
                     Level-7 subdivision (163,842 vertices) activate in Phase 4.",
                )
                .size(11.0)
                .color(palette.secondary_text),
            );
        });
    });
}
