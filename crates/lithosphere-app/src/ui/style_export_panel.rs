//! Stage 4 Inspector: Visual Style, Labels & Export panel.

use crate::app::{CountryLabelMode, LithosphereApp, ThemeMode, ViewMode, VisualMode};
use crate::ui::{ThemePalette, apply_theme, inspector_card, ochre_action_button, phase_badge, toggle_chip};
use eframe::egui;
use lithosphere_core::FlatProjection;

pub fn show(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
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

    inspector_card(ui, palette, "Cartographic Style", |ui| {
        ui.label("Visual Mode");
        for mode in [
            VisualMode::GoogleMaps,
            VisualMode::TopographicAtlas,
            VisualMode::Satellite,
            VisualMode::Scientific,
        ] {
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

        ui.add_space(6.0);
        ui.label("Country Labels");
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
        ui.checkbox(&mut app.show_graticule, "Cartographic Graticule");
        ui.checkbox(&mut app.show_layout_guides, "Layout Guides (+/-72 deg)");
    });

    ui.add_space(8.0);

    inspector_card(ui, palette, "Export", |ui| {
        ui.horizontal(|ui| {
            ui.label("Tiles, PNG & Vector");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                phase_badge(ui, palette, "Phase 5");
            });
        });
        ui.add_space(4.0);
        let _ = ochre_action_button(ui, palette, "Export Map...")
            .on_hover_text("EPSG:3857 XYZ tiles, projections, GeoJSON & SVG activate in Phase 5");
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
        inspector_card(ui, palette, "Camera Telemetry", |ui| {
            let morph_t = app.camera.morph_t(app.view_mode);
            ui.label(
                egui::RichText::new(format!(
                    "Center: {:.2} deg, {:.2} deg\nZoom: {:.2}x  Morph: {:.2}\nDistance: {:.2} R",
                    app.camera.center_lat.to_degrees(),
                    app.camera.center_lon.to_degrees(),
                    app.camera.zoom,
                    morph_t,
                    app.camera.distance(),
                ))
                .monospace()
                .size(11.0)
                .color(palette.secondary_text),
            );
        });
    });
}
