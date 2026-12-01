//! Stage 3 Inspector: World & Era political configuration panel (Phase 6 shell).

use crate::app::LithosphereApp;
use crate::ui::{ThemePalette, inspector_card, phase_badge, toggle_chip};
use eframe::egui;
use lithosphere_core::PoliticalEra;

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    inspector_card(ui, palette, "Historical Era Preset", |ui| {
        ui.horizontal(|ui| {
            ui.label("Era Chooser");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                phase_badge(ui, palette, "Phase 6");
            });
        });

        ui.add_space(4.0);

        // Switching the Era Chooser automatically snaps Max Countries to the era's default
        // (0 / 60 / 90 / 195 per Section 5.1).
        for era in [
            PoliticalEra::Uninhabited,
            PoliticalEra::AncientKingdoms,
            PoliticalEra::Colonial,
            PoliticalEra::Modern,
        ] {
            let active = app.selected_era == era;
            if ui
                .add_sized(
                    [ui.available_width(), 24.0],
                    egui::Button::new(
                        egui::RichText::new(era.label())
                            .size(11.5)
                            .color(if active { egui::Color32::WHITE } else { palette.ink }),
                    )
                    .fill(if active { palette.blue } else { palette.input })
                    .stroke(palette.ink_stroke())
                    .corner_radius(egui::CornerRadius::same(5)),
                )
                .clicked()
            {
                app.selected_era = era;
                app.max_countries = era.default_max_countries();
            }
        }
    });

    ui.add_space(8.0);

    inspector_card(ui, palette, "Polity Density", |ui| {
        let inhabited = app.selected_era != PoliticalEra::Uninhabited;
        ui.add_enabled_ui(inhabited, |ui| {
            ui.label("Max Countries (0..=250)");
            ui.add(egui::Slider::new(&mut app.max_countries, 0..=250));

            ui.add_space(4.0);
            ui.label("Bordergore");
            ui.add(egui::Slider::new(&mut app.bordergore, 0.0..=1.0).fixed_decimals(2));
        });

        if !inhabited {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("World is Uninhabited (Physical Only).")
                    .size(11.0)
                    .color(palette.secondary_text),
            );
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
        inspector_card(ui, palette, "Geographic Guardrails", |ui| {
            ui.horizontal(|ui| {
                let _ = toggle_chip(ui, palette, "Polar Exclusion +/-72 deg", true);
            });
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(
                    "Ice caps and latitudes |lat| >= 72 deg remain strictly uninhabited across all eras.",
                )
                .size(11.0)
                .color(palette.secondary_text),
            );
        });
    });
}
