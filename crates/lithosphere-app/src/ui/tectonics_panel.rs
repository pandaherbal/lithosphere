//! Stage 1 Inspector: Force-driven Tectonics controls, Freeze/Lock, and Wilson-cycle diagnostics.

use crate::app::{LithosphereApp, PlaybackSpeed};
use crate::ui::{ThemePalette, inspector_card, ochre_action_button, toggle_chip};
use eframe::egui;
use lithosphere_core::{CrustType, DEFAULT_SUBDIVISION_LEVEL, WorldStartMode};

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

    // Card 2: Lithosphere Setup (expensive sliders apply only on `drag_stopped()` — Section 8).
    inspector_card(ui, palette, "Lithosphere Setup", |ui| {
        ui.label("Starting History");
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for mode in WorldStartMode::ALL {
                let tip = match mode {
                    WorldStartMode::Mature60Myr => {
                        "Starts from dispersed continents and pre-simulates 60 Myr of gentle tectonic drift \
                         so mountain ranges, trenches, and volcanic arcs exist from the start"
                    }
                    WorldStartMode::Fresh0Myr => {
                        "Starts instantaneously at 0.0 Myr with freshly seeded continental plates"
                    }
                };
                if toggle_chip(ui, palette, mode.label(), app.start_mode_setting == mode)
                    .on_hover_text(tip)
                    .clicked()
                    && app.start_mode_setting != mode
                {
                    app.start_mode_setting = mode;
                    app.regenerate_current_seed();
                }
            }
        });

        ui.add_space(6.0);
        ui.label("Initial Tectonic Plates");
        let plates_resp = ui.add(
            egui::Slider::new(&mut app.plate_count_setting, 12..=24).suffix(" plates"),
        );
        if plates_resp.drag_stopped() {
            app.regenerate_current_seed();
        }

        ui.add_space(4.0);
        ui.label("Continental Crust Target");
        let cont_resp = ui.add(
            egui::Slider::new(&mut app.continental_ratio_setting, 0.20..=0.50).fixed_decimals(2),
        );
        if cont_resp.drag_stopped() {
            app.regenerate_current_seed();
        }

        ui.add_space(4.0);
        ui.label("Time Step (Myr / tick)");
        ui.add(
            egui::Slider::new(&mut app.dt_myr_setting, 0.5..=5.0)
                .fixed_decimals(1)
                .suffix(" Myr"),
        );

        ui.add_space(6.0);
        ui.checkbox(&mut app.show_plate_boundaries, "Overlay Plate Boundaries");

        ui.add_space(6.0);
        if toggle_chip(ui, palette, "Reset to Default", false)
            .on_hover_text("Restore default history (Mature 60 Myr), plates (18), crust ratio (0.32), step (2.0 Myr) & speed")
            .clicked()
        {
            app.reset_tectonic_settings_to_default();
        }
    });

    ui.add_space(8.0);

    // Card 3: Simulation Lifecycle (Play / Step / Freeze & Lock Tectonics — Section 4.1).
    inspector_card(ui, palette, "Wilson-Cycle Controls", |ui| {
        let frozen = app.world.tectonics.frozen;

        ui.horizontal(|ui| {
            ui.add_enabled_ui(!frozen, |ui| {
                let play_label = if app.tectonics_playing { "Pause" } else { "Play" };
                if ochre_action_button(ui, palette, play_label).clicked() {
                    app.tectonics_playing = !app.tectonics_playing;
                }

                let step_label = format!("+{:.1} Myr", app.dt_myr_setting);
                if ochre_action_button(ui, palette, &step_label).clicked() {
                    app.step_tectonics_once(app.dt_myr_setting);
                }
            });
        });

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("Playback Speed")
                .size(11.0)
                .color(palette.secondary_text),
        );
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for speed in PlaybackSpeed::ALL {
                if toggle_chip(ui, palette, speed.label(), app.playback_speed == speed).clicked() {
                    app.playback_speed = speed;
                }
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let locked_by_subdiv = app.world.physical.level > DEFAULT_SUBDIVISION_LEVEL;
            let freeze_label = if frozen {
                "Unlock Tectonics"
            } else {
                "Freeze & Lock Tectonics"
            };
            let freeze_tip = if locked_by_subdiv {
                "Subdivided L8/L9 worlds stay frozen for performance — Reset or Randomize to return to live L7"
            } else {
                "Freeze continental drift to lock geography for downstream stages"
            };
            ui.add_enabled_ui(!locked_by_subdiv, |ui| {
                if toggle_chip(ui, palette, freeze_label, frozen)
                    .on_hover_text(freeze_tip)
                    .clicked()
                {
                    app.set_tectonics_frozen(!frozen);
                }
            });

            if toggle_chip(ui, palette, "Reset", false)
                .on_hover_text("Reset the active seed back to its starting tectonic state at Level 7")
                .clicked()
            {
                app.regenerate_current_seed();
            }
        });
    });

    ui.add_space(8.0);

    // Collapsed Advanced Drawer (Section 8).
    egui::CollapsingHeader::new(
        egui::RichText::new("Advanced & Tectonic Telemetry")
            .size(12.0)
            .strong()
            .color(palette.ink),
    )
    .default_open(false)
    .show(ui, |ui| {
        inspector_card(ui, palette, "Tectonic State", |ui| {
            let n = app.world.physical.positions.len().max(1);
            let cont_cells = app
                .world
                .physical
                .crust_type
                .iter()
                .filter(|&&c| c == CrustType::Continental)
                .count();
            let cont_pct = 100.0 * cont_cells as f32 / n as f32;
            let net_omega = app.world.tectonics.net_angular_momentum().length() / n as f32;

            metric_row(ui, palette, "Status", app.world.tectonics.status.label());
            metric_row(
                ui,
                palette,
                "Active Plates",
                &format!("{}", app.world.tectonics.active_plate_count()),
            );
            metric_row(ui, palette, "Continental Area", &format!("{cont_pct:.1}%"));
            metric_row(
                ui,
                palette,
                "Sutures / Rifts",
                &format!(
                    "{} / {}",
                    app.world.tectonics.suture_events, app.world.tectonics.rift_events
                ),
            );
            metric_row(ui, palette, "Mantle Hotspots", &format!("{}", app.world.tectonics.hotspots.len()));
            metric_row(ui, palette, "Net NNR |w|", &format!("{net_omega:.2e}"));
        });

        ui.add_space(6.0);

        inspector_card(ui, palette, "Icosphere Topology", |ui| {
            let v = app.world.physical.positions.len();
            let f = app.world.physical.triangles.len();
            let e = f * 3 / 2;
            let euler = v as isize - e as isize + f as isize;

            metric_row(ui, palette, "Subdivision Level", &format!("L{}", app.world.physical.level));
            metric_row(ui, palette, "Vertices (V)", &format!("{v}"));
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
