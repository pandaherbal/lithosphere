//! Workspace 1 (`Planet`): World Seed, Planet Generation, Wilson-Cycle Tectonics,
//! and Progressive Mesh Resolution (L7 -> L8 -> L9).

use crate::app::{LithosphereApp, PlaybackSpeed};
use crate::ui::{ThemePalette, inspector_card, metric_row, ochre_action_button, toggle_chip};
use eframe::egui;
use lithosphere_core::{CrustType, DEFAULT_SUBDIVISION_LEVEL, WorldStartMode};

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    // Card 1: World Seed + Apply + Randomize
    inspector_card(ui, palette, "World Seed", |ui| {
        ui.horizontal(|ui| {
            let btn_reserve = 148.0;
            let input_width = (ui.available_width() - btn_reserve).max(70.0);
            let edit = egui::TextEdit::singleline(&mut app.seed_input)
                .font(egui::TextStyle::Monospace)
                .desired_width(input_width);
            let resp = ui.add(edit);
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                app.apply_seed_from_input();
            }

            if toggle_chip(ui, palette, "Apply", false)
                .on_hover_text("Generate planet from the entered seed (or press Enter)")
                .clicked()
            {
                app.apply_seed_from_input();
            }

            if ochre_action_button(ui, palette, "Random")
                .on_hover_text("Generate a new random planet seed")
                .clicked()
            {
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

        // Live Ocean % vs. Land % surface composition (aware of current sea level offset).
        let elevs = &app.world.physical.elevation;
        let sea_level = app.sea_level_offset_m;
        let step = if elevs.len() > 200_000 { 4 } else { 1 };
        let mut sampled = 0usize;
        let mut land_cnt = 0usize;
        for &z in elevs.iter().step_by(step) {
            sampled += 1;
            if z > sea_level {
                land_cnt += 1;
            }
        }
        let land_frac = if sampled > 0 {
            land_cnt as f32 / sampled as f32
        } else {
            0.0
        };
        let ocean_frac = (1.0 - land_frac).clamp(0.0, 1.0);
        let ocean_pct = ocean_frac * 100.0;
        let land_pct = land_frac * 100.0;

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!("Ocean {ocean_pct:.1}%"))
                    .monospace()
                    .size(10.5)
                    .color(palette.blue),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("Land {land_pct:.1}%"))
                        .monospace()
                        .size(10.5)
                        .color(palette.ink),
                );
            });
        });

        // Compact Ink & Paper proportional bar (Ocean blue | Land sage-green).
        let (bar_rect, _) =
            ui.allocate_exact_size(egui::vec2(ui.available_width(), 6.0), egui::Sense::hover());
        let split_x = bar_rect.left() + bar_rect.width() * ocean_frac;
        let ocean_rect =
            egui::Rect::from_min_max(bar_rect.min, egui::pos2(split_x, bar_rect.max.y));
        let land_rect =
            egui::Rect::from_min_max(egui::pos2(split_x, bar_rect.min.y), bar_rect.max);
        let land_fill = if palette.is_dark {
            egui::Color32::from_rgb(0x6E, 0x9C, 0x62)
        } else {
            egui::Color32::from_rgb(0x5E, 0x8C, 0x52)
        };
        let painter = ui.painter();
        painter.rect_filled(ocean_rect, 2.0, palette.blue);
        painter.rect_filled(land_rect, 2.0, land_fill);
        painter.rect_stroke(
            bar_rect,
            2.0,
            egui::Stroke::new(1.0, palette.ink),
            egui::StrokeKind::Outside,
        );
    });

    ui.add_space(8.0);

    // Card 2: Planet Generation (regenerates world on release)
    inspector_card(ui, palette, "Planet Generation", |ui| {
        ui.label("Starting History");
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for mode in WorldStartMode::ALL {
                let tip = match mode {
                    WorldStartMode::Mature60Myr => {
                        "Pre-simulates 60 Myr of plate drift so mountain ranges, trenches, \
                         and volcanic arcs exist immediately"
                    }
                    WorldStartMode::Fresh0Myr => {
                        "Starts instantly at 0.0 Myr with freshly seeded tectonic plates"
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
        ui.label("Continental Crust Ratio");
        let cont_resp = ui.add(
            egui::Slider::new(&mut app.continental_ratio_setting, 0.20..=0.50).fixed_decimals(2),
        );
        if cont_resp.drag_stopped() {
            app.regenerate_current_seed();
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Sliders rebuild on release")
                    .size(10.0)
                    .color(palette.secondary_text),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if toggle_chip(ui, palette, "Reset Defaults", false)
                    .on_hover_text(
                        "Restore default history (Fresh 0 Myr), plates (18), crust ratio (0.32), step (2.0 Myr) & speed",
                    )
                    .clicked()
                {
                    app.reset_tectonic_settings_to_default();
                }
            });
        });
    });

    ui.add_space(8.0);

    // Card 3: Tectonic Drift Simulation (Play/Pause/+Myr live in bottom playback bar)
    inspector_card(ui, palette, "Plate Drift", |ui| {
        ui.label("Time Step (Myr / tick)");
        ui.add(
            egui::Slider::new(&mut app.dt_myr_setting, 0.5..=5.0)
                .fixed_decimals(1)
                .suffix(" Myr"),
        );

        ui.add_space(5.0);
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
        let frozen = app.world.tectonics.frozen;
        ui.label(
            egui::RichText::new("Custom Jump (Myr)")
                .size(11.0)
                .color(palette.secondary_text),
        );
        ui.add_enabled_ui(!frozen && !app.worker_busy, |ui| {
            ui.horizontal(|ui| {
                let btn_reserve = 92.0;
                let input_width = (ui.available_width() - btn_reserve).max(70.0);
                let edit = egui::TextEdit::singleline(&mut app.custom_myr_input)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(input_width)
                    .hint_text("e.g. 50");
                let resp = ui.add(edit);
                if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    app.simulate_custom_myr();
                }
                if ochre_action_button(ui, palette, "Simulate")
                    .on_hover_text(
                        "Fast-forward plate tectonics by the entered Myr (0.5..2000 Myr) and rebuild climate/rivers once at the end",
                    )
                    .clicked()
                {
                    app.simulate_custom_myr();
                }
            });
        });

        ui.add_space(6.0);
        let locked_by_subdiv = app.world.physical.level > DEFAULT_SUBDIVISION_LEVEL;
        ui.horizontal(|ui| {
            let freeze_label = if frozen {
                "Unlock Drift"
            } else {
                "Freeze & Lock"
            };
            let freeze_tip = if locked_by_subdiv {
                "Subdivided L8/L9 worlds stay frozen — click Restart Seed to return to live L7"
            } else {
                "Freeze plate drift to lock continents for sculpting and export"
            };
            ui.add_enabled_ui(!locked_by_subdiv, |ui| {
                if toggle_chip(ui, palette, freeze_label, frozen)
                    .on_hover_text(freeze_tip)
                    .clicked()
                {
                    app.set_tectonics_frozen(!frozen);
                }
            });

            if toggle_chip(ui, palette, "Restart Seed", false)
                .on_hover_text("Reset the active seed back to its starting state at Level 7")
                .clicked()
            {
                app.regenerate_current_seed();
            }
        });

        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("Use the bottom Playback bar or Space to Play/Pause.")
                .size(10.0)
                .color(palette.secondary_text),
        );
    });

    ui.add_space(8.0);

    // Card 4: Progressive High-Resolution Subdivision (L7 live -> L8 High-Res -> L9 Ultra-Res)
    inspector_card(ui, palette, "Mesh Detail", |ui| {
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
            egui::RichText::new(format!(
                "Active: Level {level} ({verts_label} · ~{spacing_km} km)"
            ))
            .monospace()
            .size(10.5)
            .color(palette.ink),
        );

        ui.add_space(5.0);
        if level < 8 {
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if ochre_action_button(ui, palette, "Subdivide to High-Res (L8 · 655k)")
                    .on_hover_text(
                        "Freezes tectonics and subdivides to 655,362 vertices (~26 km spacing) \
                         for crisp coastlines and detailed lakes",
                    )
                    .clicked()
                {
                    app.subdivide_to_high_res();
                }
            });
        } else if level == 8 {
            ui.label(
                egui::RichText::new("High-Res Level 8 active (tectonics frozen).")
                    .size(10.5)
                    .color(palette.blue),
            );
            ui.add_space(4.0);
            ui.add_enabled_ui(!app.worker_busy, |ui| {
                if ochre_action_button(ui, palette, "Finalize Ultra-Res (L9 · 2.6M)")
                    .on_hover_text(
                        "Final export resolution: 2,621,442 vertices (~13 km spacing). \
                         Uses ~2 GB RAM and takes ~5 seconds.",
                    )
                    .clicked()
                {
                    app.subdivide_to_high_res();
                }
            });
        } else {
            ui.label(
                egui::RichText::new("Ultra-Res Level 9 active (2.62M verts, tectonics frozen).")
                    .size(10.5)
                    .color(palette.blue),
            );
        }
    });

    ui.add_space(8.0);

    // Collapsed Telemetry Drawer
    egui::CollapsingHeader::new(
        egui::RichText::new("Tectonic & Mesh Telemetry")
            .size(11.5)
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
            metric_row(
                ui,
                palette,
                "Mantle Hotspots",
                &format!("{}", app.world.tectonics.hotspots.len()),
            );
            let active_volc = app
                .world
                .tectonics
                .volcanoes
                .iter()
                .filter(|v| v.activity == lithosphere_core::VolcanoActivity::Active)
                .count();
            metric_row(
                ui,
                palette,
                "Volcanoes",
                &format!("{} ({active_volc} active)", app.world.tectonics.volcanoes.len()),
            );
            metric_row(ui, palette, "Net NNR |w|", &format!("{net_omega:.2e}"));
        });

        ui.add_space(6.0);

        inspector_card(ui, palette, "Icosphere Topology", |ui| {
            let v = app.world.physical.positions.len();
            let f = app.world.physical.triangles.len();
            let e = f * 3 / 2;
            let euler = v as isize - e as isize + f as isize;

            metric_row(
                ui,
                palette,
                "Subdivision Level",
                &format!("L{}", app.world.physical.level),
            );
            metric_row(ui, palette, "Vertices (V)", &format!("{v}"));
            metric_row(ui, palette, "Triangles (F)", &format!("{f}"));
            metric_row(ui, palette, "Euler (V - E + F)", &format!("{euler}"));
        });
    });
}
