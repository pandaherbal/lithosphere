//! Stage 1 Inspector: Tectonics controls & Level-6 icosphere diagnostics.

use crate::app::LithosphereApp;
use crate::ui::{ThemePalette, inspector_card, ochre_action_button, phase_badge};
use eframe::egui;

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: World Seed + Randomize (flexible TextEdit width so button never clips — Section 8).
    inspector_card(ui, palette, "World Seed", |ui| {
        ui.horizontal(|ui| {
            let btn_reserve = 92.0;
            let input_width = (ui.available_width() - btn_reserve).max(80.0);
            let edit = egui::TextEdit::singleline(&mut app.seed_input)
                .font(egui::TextStyle::Monospace)
                .desired_width(input_width);
            let resp = ui.add(edit);
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                app.apply_seed_from_input();
            }

            if ochre_action_button(ui, palette, "Randomize").clicked() {
                app.randomize_seed();
            }
        });

        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(format!("Active Seed: {}", app.world.seed))
                .monospace()
                .size(10.5)
                .color(palette.secondary_text),
        );
    });

    ui.add_space(8.0);

    // Card 2: Plate Configuration (Phase 3 preview controls in the Phase 1 shell).
    inspector_card(ui, palette, "Lithosphere Setup", |ui| {
        ui.horizontal(|ui| {
            ui.label("Tectonic Plates");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                phase_badge(ui, palette, "Phase 3");
            });
        });
        ui.add(egui::Slider::new(&mut app.plate_count_setting, 12..=24).suffix(" plates"));

        ui.add_space(4.0);
        ui.label("Continental Crust Target");
        ui.add(
            egui::Slider::new(&mut app.continental_ratio_setting, 0.20..=0.50)
                .fixed_decimals(2),
        );

        ui.add_space(4.0);
        ui.label("Time Step (Myr / tick)");
        ui.add(
            egui::Slider::new(&mut app.dt_myr_setting, 2.0..=5.0)
                .fixed_decimals(1)
                .suffix(" Myr"),
        );
    });

    ui.add_space(8.0);

    // Collapsed Advanced Drawer (Section 8).
    egui::CollapsingHeader::new(
        egui::RichText::new("Advanced & Mesh Diagnostics")
            .size(12.0)
            .strong()
            .color(palette.ink),
    )
    .default_open(false)
    .show(ui, |ui| {
        inspector_card(ui, palette, "Icosphere Topology", |ui| {
            let v = app.world.physical.positions.len();
            let f = app.world.physical.triangles.len();
            let e = f * 3 / 2;
            let euler = v as isize - e as isize + f as isize;

            metric_row(ui, palette, "Subdivision Level", &format!("L{}", app.world.physical.level));
            metric_row(ui, palette, "Vertices (V)", &format!("{v}"));
            metric_row(ui, palette, "Edges (E)", &format!("{e}"));
            metric_row(ui, palette, "Triangles (F)", &format!("{f}"));
            metric_row(ui, palette, "Euler (V - E + F)", &format!("{euler}"));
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
