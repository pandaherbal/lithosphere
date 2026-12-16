//! Cartographic Neo-Brutalism ("Ink & Paper") design system, top studio bar,
//! labeled workspace sidebar, and responsive zero-overlap viewport HUD.

pub mod style_export_panel;
pub mod tectonics_panel;
pub mod terrain_panel;
#[allow(dead_code)]
pub mod world_era_panel;

use crate::app::{
    ActiveStage, LithosphereApp, ScientificOverlay, ThemeMode, ViewMode, VisualMode,
};
use eframe::egui::{self, Color32, CornerRadius, Margin, Pos2, Rect, Sense, Shadow, Stroke, Vec2};
use lithosphere_core::{
    CrustType, FlatProjection, PaintBrushTool, WilsonStatus, format_lat_lon,
};

/// Default width of the unified collapsible, resizable workspace sidebar.
pub const INSPECTOR_WIDTH: f32 = 312.0;

/// Height of the compact top studio bar.
pub const TOP_BAR_HEIGHT: f32 = 40.0;

/// Viewport width below which the bottom-center Tectonics bar stacks above the bottom HUD row.
const HUD_STACK_THRESHOLD_PX: f32 = 980.0;

/// Resolved color tokens for the active "Ink & Paper" or "Blueprint Dark" theme.
#[derive(Debug, Clone, Copy)]
pub struct ThemePalette {
    pub is_dark: bool,
    pub surface: Color32,
    pub card: Color32,
    pub input: Color32,
    pub viewport_bg: Color32,
    pub ink: Color32,
    pub secondary_text: Color32,
    pub blue: Color32,
    pub ochre: Color32,
    pub shadow_color: Color32,
}

impl ThemePalette {
    pub const fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Paper => Self {
                is_dark: false,
                surface: Color32::from_rgb(0xF6, 0xF4, 0xEE),
                card: Color32::from_rgb(0xFF, 0xFF, 0xFF),
                input: Color32::from_rgb(0xFA, 0xF9, 0xF5),
                viewport_bg: Color32::from_rgb(0xEA, 0xE6, 0xDC),
                ink: Color32::from_rgb(0x18, 0x1A, 0x1C),
                secondary_text: Color32::from_rgb(0x5A, 0x60, 0x68),
                blue: Color32::from_rgb(0x3A, 0x86, 0xC8),
                ochre: Color32::from_rgb(0xF2, 0xC1, 0x4E),
                shadow_color: Color32::from_rgb(0x18, 0x1A, 0x1C),
            },
            ThemeMode::BlueprintDark => Self {
                is_dark: true,
                surface: Color32::from_rgb(0x12, 0x16, 0x1E),
                card: Color32::from_rgb(0x1A, 0x20, 0x2C),
                input: Color32::from_rgb(0x15, 0x1B, 0x26),
                viewport_bg: Color32::from_rgb(0x0D, 0x11, 0x17),
                ink: Color32::from_rgb(0xE8, 0xED, 0xF5),
                secondary_text: Color32::from_rgb(0x98, 0xA6, 0xBC),
                blue: Color32::from_rgb(0x4B, 0x9C, 0xE2),
                ochre: Color32::from_rgb(0xF2, 0xC1, 0x4E),
                shadow_color: Color32::from_rgb(0x04, 0x06, 0x0A),
            },
        }
    }

    /// Standard crisp `1.5px` ink outline stroke.
    pub const fn ink_stroke(self) -> Stroke {
        Stroke {
            width: 1.5,
            color: self.ink,
        }
    }

    /// Subtle `1.0px` drafting divider line.
    pub fn subtle_stroke(self) -> Stroke {
        let color = if self.is_dark {
            Color32::from_rgba_unmultiplied(0xE8, 0xED, 0xF5, 42)
        } else {
            Color32::from_rgba_unmultiplied(0x18, 0x1A, 0x1C, 38)
        };
        Stroke::new(1.0, color)
    }

    /// Hard `2px 2px 0px` offset shadow (used ONLY on floating HUD pills & primary action triggers).
    pub const fn hard_shadow(self) -> Shadow {
        Shadow {
            offset: [2, 2],
            blur: 0,
            spread: 0,
            color: self.shadow_color,
        }
    }

    /// Dark ink text color used over ochre yellow triggers in both themes for high contrast.
    pub const fn ochre_ink() -> Color32 {
        Color32::from_rgb(0x18, 0x1A, 0x1C)
    }
}

/// Applies the "Cartographic Neo-Brutalism (Ink & Paper)" theme to the `egui::Context`.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    let p = ThemePalette::for_mode(mode);
    let mut style = (*ctx.global_style()).clone();

    style.spacing.item_spacing = Vec2::new(7.0, 6.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(8);
    style.spacing.indent = 14.0;
    style.spacing.slider_width = 142.0;
    style.spacing.slider_rail_height = 6.0;

    let mut visuals = if p.is_dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    visuals.slider_trailing_fill = true;

    visuals.panel_fill = p.surface;
    visuals.window_fill = p.card;
    visuals.extreme_bg_color = p.input;
    visuals.faint_bg_color = p.input;
    visuals.override_text_color = Some(p.ink);
    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.window_stroke = p.ink_stroke();
    visuals.window_shadow = p.hard_shadow();
    visuals.popup_shadow = p.hard_shadow();
    visuals.menu_corner_radius = CornerRadius::same(5);

    visuals.selection.bg_fill = p.blue;
    visuals.selection.stroke = Stroke::new(1.5, Color32::WHITE);

    let radius = CornerRadius::same(5);
    visuals.widgets.noninteractive.bg_fill = p.surface;
    visuals.widgets.noninteractive.weak_bg_fill = p.input;
    visuals.widgets.noninteractive.bg_stroke = p.ink_stroke();
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.5, p.ink);
    visuals.widgets.noninteractive.corner_radius = radius;

    let slider_rail_bg = if p.is_dark {
        Color32::from_rgb(0x28, 0x33, 0x47)
    } else {
        Color32::from_rgb(0xDE, 0xD8, 0xCA)
    };

    visuals.widgets.inactive.bg_fill = slider_rail_bg;
    visuals.widgets.inactive.weak_bg_fill = p.input;
    visuals.widgets.inactive.bg_stroke = p.ink_stroke();
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.5, p.ink);
    visuals.widgets.inactive.corner_radius = radius;

    visuals.widgets.hovered.bg_fill = if p.is_dark {
        Color32::from_rgb(0x23, 0x2B, 0x3B)
    } else {
        Color32::from_rgb(0xEF, 0xEC, 0xE2)
    };
    visuals.widgets.hovered.weak_bg_fill = visuals.widgets.hovered.bg_fill;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.5, p.blue);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5, p.ink);
    visuals.widgets.hovered.corner_radius = radius;

    visuals.widgets.active.bg_fill = p.blue;
    visuals.widgets.active.weak_bg_fill = p.blue;
    visuals.widgets.active.bg_stroke = p.ink_stroke();
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, Color32::WHITE);
    visuals.widgets.active.corner_radius = radius;

    visuals.widgets.open.bg_fill = p.card;
    visuals.widgets.open.weak_bg_fill = p.input;
    visuals.widgets.open.bg_stroke = Stroke::new(1.5, p.blue);
    visuals.widgets.open.fg_stroke = Stroke::new(1.5, p.ink);
    visuals.widgets.open.corner_radius = radius;

    style.visuals = visuals;
    ctx.set_global_style(style);
}

/// Renders an inner inspector card (flat, NO drop shadow, crisp `1.5px` ink outline).
pub fn inspector_card(
    ui: &mut egui::Ui,
    palette: ThemePalette,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    egui::Frame::NONE
        .fill(palette.card)
        .stroke(palette.ink_stroke())
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title.to_uppercase())
                    .size(10.5)
                    .strong()
                    .color(palette.secondary_text),
            );
            ui.add_space(4.0);
            add_contents(ui);
        });
}

/// High-priority ochre yellow action button (`#F2C14E`) with `#181A1C` ink text and hard `2px 2px 0px` shadow.
pub fn ochre_action_button(ui: &mut egui::Ui, palette: ThemePalette, label: &str) -> egui::Response {
    let font_id = egui::FontId::proportional(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_id, ThemePalette::ochre_ink());
    let desired = Vec2::new(galley.size().x + 16.0, 25.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    let painter = ui.painter();
    let rounding = CornerRadius::same(5);
    let press_offset = if response.is_pointer_button_down_on() {
        Vec2::new(1.5, 1.5)
    } else {
        Vec2::ZERO
    };

    if press_offset == Vec2::ZERO {
        let shadow_rect = rect.translate(Vec2::new(2.0, 2.0));
        painter.rect_filled(shadow_rect, rounding, palette.shadow_color);
    }

    let btn_rect = rect.translate(press_offset);
    let fill = if response.hovered() {
        Color32::from_rgb(0xF6, 0xCC, 0x67)
    } else {
        palette.ochre
    };
    painter.rect_filled(btn_rect, rounding, fill);
    painter.rect_stroke(btn_rect, rounding, palette.ink_stroke(), egui::StrokeKind::Inside);

    let text_pos = btn_rect.center() - galley.size() * 0.5;
    painter.galley(text_pos, galley, ThemePalette::ochre_ink());

    response
}

/// Compact cartographic toggle pill button (blue fill + white text when active).
pub fn toggle_chip(
    ui: &mut egui::Ui,
    palette: ThemePalette,
    label: &str,
    active: bool,
) -> egui::Response {
    let text_color = if active { Color32::WHITE } else { palette.ink };
    let fill = if active { palette.blue } else { palette.input };
    let btn = egui::Button::new(egui::RichText::new(label).size(11.5).color(text_color))
        .fill(fill)
        .stroke(palette.ink_stroke())
        .corner_radius(CornerRadius::same(5))
        .min_size(Vec2::new(0.0, 23.0));
    ui.add(btn)
}

/// Small status badge rendered inside cards.
pub fn phase_badge(ui: &mut egui::Ui, palette: ThemePalette, text: &str) {
    egui::Frame::NONE
        .fill(palette.input)
        .stroke(Stroke::new(1.0, palette.secondary_text))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .monospace()
                    .size(10.0)
                    .color(palette.secondary_text),
            );
        });
}

/// Compact metric key/value row used inside collapsible stats cards.
pub fn metric_row(ui: &mut egui::Ui, palette: ThemePalette, label: &str, value: &str) {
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

// ============================================================================
// 1. Compact Top Studio Bar (Global File I/O, Map Style, Overlays, Theme)
// ============================================================================

pub fn show_top_bar(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    let bar_frame = egui::Frame::NONE
        .fill(palette.surface)
        .inner_margin(Margin::symmetric(10, 6));

    let panel_resp = egui::Panel::top("lithosphere_top_bar")
        .exact_size(TOP_BAR_HEIGHT)
        .resizable(false)
        .show_separator_line(false)
        .frame(bar_frame)
        .show(ui, |ui| {
            let total_w = ui.available_width();
            let compact_overlays = total_w < 1120.0;

            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // Brand emblem + title
                let (emblem_rect, _) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::hover());
                draw_brand_emblem(ui.painter(), emblem_rect, palette);
                ui.label(
                    egui::RichText::new("Lithosphere")
                        .size(13.5)
                        .strong()
                        .color(palette.ink),
                );

                hud_divider(ui, palette);

                // Project File I/O (Open / Save .litho) — always 1 click away!
                ui.add_enabled_ui(!app.worker_busy, |ui| {
                    if toggle_chip(ui, palette, "Open", false)
                        .on_hover_text("Open a saved .litho project")
                        .clicked()
                    {
                        app.load_project_dialog();
                    }
                    if toggle_chip(ui, palette, "Save", false)
                        .on_hover_text("Save world, edits, climate & camera to .litho")
                        .clicked()
                    {
                        app.save_project_dialog();
                    }
                });

                hud_divider(ui, palette);

                // Global Map Style Switcher (Satellite | Maps | Atlas | Data)
                ui.label(
                    egui::RichText::new("STYLE")
                        .size(9.5)
                        .strong()
                        .color(palette.secondary_text),
                );
                for mode in VisualMode::TOP_BAR_ORDER {
                    let active = app.visual_mode == mode;
                    if toggle_chip(ui, palette, mode.short_label(), active)
                        .on_hover_text(mode.label())
                        .clicked()
                    {
                        app.visual_mode = mode;
                    }
                }

                // Right-aligned global overlays & theme switcher
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;

                    // Theme toggle (Paper / Dark)
                    let theme_label = match app.theme {
                        ThemeMode::Paper => "Dark",
                        ThemeMode::BlueprintDark => "Paper",
                    };
                    let theme_tip = match app.theme {
                        ThemeMode::Paper => "Switch to Blueprint Dark theme",
                        ThemeMode::BlueprintDark => "Switch to Warm Drafting Paper theme",
                    };
                    if toggle_chip(ui, palette, theme_label, false)
                        .on_hover_text(theme_tip)
                        .clicked()
                    {
                        app.theme = app.theme.toggled();
                        apply_theme(ui.ctx(), app.theme);
                    }

                    hud_divider(ui, palette);

                    if compact_overlays {
                        // Compact dropdown popover on narrower windows so nothing ever clips.
                        let active_count = [
                            app.show_rivers,
                            app.show_labels,
                            app.show_wind_streams,
                            app.show_ocean_currents,
                            app.show_plate_boundaries,
                            app.show_graticule,
                            app.show_layout_guides,
                        ]
                        .into_iter()
                        .filter(|&b| b)
                        .count();
                        ui.menu_button(
                            egui::RichText::new(format!("Layers ({active_count})"))
                                .size(11.5)
                                .color(palette.ink),
                            |ui| {
                                ui.checkbox(&mut app.show_rivers, "Vector Rivers");
                                ui.checkbox(&mut app.show_labels, "Map Labels");
                                ui.checkbox(&mut app.show_wind_streams, "Animated Winds");
                                ui.checkbox(&mut app.show_ocean_currents, "Ocean Currents");
                                ui.checkbox(&mut app.show_plate_boundaries, "Plate Boundaries");
                                ui.checkbox(&mut app.show_graticule, "Lat/Lon Grid");
                                ui.checkbox(&mut app.show_layout_guides, "Layout Guides (+/-72 deg)");
                                ui.separator();
                                ui.checkbox(&mut app.transect.active, "Cross-Section Transect (A→B)");
                            },
                        );
                    } else {
                        // Inline single-click overlay chips (right-to-left order!)
                        if toggle_chip(ui, palette, "Transect", app.transect.active)
                            .on_hover_text("Plot great-circle Elevation & Climate Cross-Section (click A then B)")
                            .clicked()
                        {
                            app.transect.active = !app.transect.active;
                            if !app.transect.active {
                                app.transect.clear();
                            }
                        }
                        if toggle_chip(ui, palette, "Guides", app.show_layout_guides)
                            .on_hover_text("Toggle drafting dot grid & +/-72 deg polar lines")
                            .clicked()
                        {
                            app.show_layout_guides = !app.show_layout_guides;
                        }
                        if toggle_chip(ui, palette, "Grid", app.show_graticule)
                            .on_hover_text("Toggle latitude / longitude graticule")
                            .clicked()
                        {
                            app.show_graticule = !app.show_graticule;
                        }
                        if toggle_chip(ui, palette, "Plates", app.show_plate_boundaries)
                            .on_hover_text("Overlay tectonic plate boundaries")
                            .clicked()
                        {
                            app.show_plate_boundaries = !app.show_plate_boundaries;
                        }
                        if toggle_chip(ui, palette, "Currents", app.show_ocean_currents)
                            .on_hover_text("Overlay animated warm & cold ocean currents on any map style")
                            .clicked()
                        {
                            app.show_ocean_currents = !app.show_ocean_currents;
                        }
                        if toggle_chip(ui, palette, "Winds", app.show_wind_streams)
                            .on_hover_text("Overlay animated spherical wind streamlines on any map style")
                            .clicked()
                        {
                            app.show_wind_streams = !app.show_wind_streams;
                        }
                        if toggle_chip(ui, palette, "Labels", app.show_labels)
                            .on_hover_text("Toggle map labels (configure categories in Export)")
                            .clicked()
                        {
                            app.show_labels = !app.show_labels;
                        }
                        if toggle_chip(ui, palette, "Rivers", app.show_rivers)
                            .on_hover_text("Toggle vector rivers")
                            .clicked()
                        {
                            app.show_rivers = !app.show_rivers;
                        }
                        ui.label(
                            egui::RichText::new("LAYERS")
                                .size(9.5)
                                .strong()
                                .color(palette.secondary_text),
                        );
                    }
                });
            });
        });

    // Crisp full-width 1.5px ink rule under the top bar.
    let outer = panel_resp.response.rect;
    let y = outer.bottom() - 0.75;
    ui.ctx()
        .layer_painter(panel_resp.response.layer_id)
        .line_segment(
            [Pos2::new(outer.left(), y), Pos2::new(outer.right(), y)],
            palette.ink_stroke(),
        );
}

// ============================================================================
// 2. Unified Collapsible Studio Sidebar with Labeled Workspace Tabs
// ============================================================================

pub fn show_inspector(ui: &mut egui::Ui, app: &mut LithosphereApp, palette: ThemePalette) {
    if !app.inspector_open {
        return;
    }

    let inspector_frame = egui::Frame::NONE
        .fill(palette.surface)
        .inner_margin(Margin::symmetric(10, 10));

    let panel_resp = egui::Panel::left("lithosphere_inspector")
        .default_size(INSPECTOR_WIDTH)
        .min_size(276.0)
        .max_size(480.0)
        .resizable(true)
        .show_separator_line(false)
        .frame(inspector_frame)
        .show(ui, |ui| {
            let panel_rect = ui.max_rect();

            // Labeled workspace bar (Planet | Sculpt | Climate | Export) — adapts smoothly as sidebar resizes.
            let tab_count = ActiveStage::ALL.len() as f32;
            let tab_gap = 4.0;
            let tab_w = ((ui.available_width() - tab_gap * (tab_count - 1.0)) / tab_count)
                .floor()
                .max(48.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = tab_gap;
                for stage in ActiveStage::ALL {
                    let active = app.active_stage == stage;
                    let text_color = if active { Color32::WHITE } else { palette.ink };
                    let fill = if active { palette.blue } else { palette.card };
                    let resp = ui
                        .add_sized(
                            [tab_w, 26.0],
                            egui::Button::new(
                                egui::RichText::new(stage.tab_label())
                                    .size(11.5)
                                    .strong()
                                    .color(text_color),
                            )
                            .fill(fill)
                            .stroke(palette.ink_stroke())
                            .corner_radius(CornerRadius::same(5)),
                        )
                        .on_hover_text(format!(
                            "{} — {} (Key {})",
                            stage.title(),
                            stage.subtitle(),
                            stage.shortcut_hint()
                        ));
                    if resp.clicked() {
                        app.active_stage = stage;
                    }
                }
            });

            ui.add_space(8.0);

            // Active workspace title + collapse button
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(
                        egui::RichText::new(app.active_stage.title())
                            .size(14.0)
                            .strong()
                            .color(palette.ink),
                    );
                    ui.label(
                        egui::RichText::new(app.active_stage.subtitle())
                            .size(10.5)
                            .color(palette.secondary_text),
                    );
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let close_btn = egui::Button::new(
                        egui::RichText::new("<<")
                            .monospace()
                            .size(11.0)
                            .color(palette.ink),
                    )
                    .fill(palette.card)
                    .stroke(palette.ink_stroke())
                    .corner_radius(CornerRadius::same(5))
                    .min_size(Vec2::new(26.0, 22.0));
                    if ui
                        .add(close_btn)
                        .on_hover_text("Collapse sidebar for full-screen viewport")
                        .clicked()
                    {
                        app.inspector_open = false;
                    }
                });
            });

            ui.add_space(6.0);
            ui.painter().line_segment(
                [
                    Pos2::new(panel_rect.left() + 10.0, ui.cursor().top()),
                    Pos2::new(panel_rect.right() - 10.0, ui.cursor().top()),
                ],
                palette.subtle_stroke(),
            );
            ui.add_space(8.0);

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| match app.active_stage {
                    ActiveStage::Planet => tectonics_panel::show(ui, app, palette),
                    ActiveStage::Sculpt => terrain_panel::show_sculpt(ui, app, palette),
                    ActiveStage::Climate => terrain_panel::show_climate(ui, app, palette),
                    ActiveStage::Export => style_export_panel::show(ui, app, palette),
                });
        });

    let outer = panel_resp.response.rect;
    let x = outer.right() - 0.75;
    ui.ctx()
        .layer_painter(panel_resp.response.layer_id)
        .line_segment(
            [Pos2::new(x, outer.top()), Pos2::new(x, outer.bottom())],
            palette.ink_stroke(),
        );
}

// ============================================================================
// 3. Responsive Zero-Overlap Floating Viewport HUD
// ============================================================================

pub fn show_viewport_hud(
    ctx: &egui::Context,
    viewport_rect: Rect,
    app: &mut LithosphereApp,
    palette: ThemePalette,
) {
    let margin = 12.0;
    let stack_tectonics_bar = viewport_rect.width() < HUD_STACK_THRESHOLD_PX;
    let hud_frame = egui::Frame::NONE
        .fill(palette.card)
        .stroke(palette.ink_stroke())
        .corner_radius(CornerRadius::same(6))
        .shadow(palette.hard_shadow())
        .inner_margin(Margin::symmetric(9, 6));

    // Top-Left: Reopen sidebar pill (visible ONLY when sidebar is collapsed).
    if !app.inspector_open {
        egui::Area::new(egui::Id::unique("hud_reopen_sidebar"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::LEFT_TOP)
            .fixed_pos(Pos2::new(viewport_rect.left() + margin, viewport_rect.top() + margin))
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!(">> {}", app.active_stage.tab_label()))
                                    .size(11.5)
                                    .strong()
                                    .color(palette.ink),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        )
                        .on_hover_text("Expand workspace panel (keys 1-4)")
                        .clicked()
                    {
                        app.inspector_open = true;
                    }
                });
            });
    }

    // Top-Center contextual pills:
    //  a) Scientific Data Layer selector when `VisualMode::Scientific` is active
    //  b) Active Sculpt Brush banner when any paint brush is active (prevents getting stuck!)
    let mut top_center_y = viewport_rect.top() + margin;

    if app.visual_mode == VisualMode::Scientific {
        let data_resp = egui::Area::new(egui::Id::unique("hud_data_layer_bar"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(Pos2::new(viewport_rect.center().x, top_center_y))
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            egui::RichText::new("DATA")
                                .size(9.5)
                                .strong()
                                .color(palette.secondary_text),
                        );
                        for overlay in ScientificOverlay::ALL {
                            let active = app.scientific_overlay == overlay;
                            if toggle_chip(ui, palette, overlay.short_label(), active)
                                .on_hover_text(overlay.label())
                                .clicked()
                            {
                                app.scientific_overlay = overlay;
                            }
                        }
                    });
                });
            });
        top_center_y = data_resp.response.rect.bottom() + 8.0;
    }

    if app.brush_tool.is_paint_mode() {
        let brush_frame = egui::Frame::NONE
            .fill(palette.ochre)
            .stroke(palette.ink_stroke())
            .corner_radius(CornerRadius::same(6))
            .shadow(palette.hard_shadow())
            .inner_margin(Margin::symmetric(10, 5));

        egui::Area::new(egui::Id::unique("hud_active_brush_banner"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(Pos2::new(viewport_rect.center().x, top_center_y))
            .show(ctx, |ui| {
                brush_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "SCULPT: {} ({:.1} deg)",
                                app.brush_tool.label(),
                                app.brush_radius_deg
                            ))
                            .size(11.5)
                            .strong()
                            .color(ThemePalette::ochre_ink()),
                        );
                        ui.label(
                            egui::RichText::new("Left-drag: Paint · Right-drag: Orbit")
                                .size(10.5)
                                .color(ThemePalette::ochre_ink()),
                        );
                        let exit_btn = egui::Button::new(
                            egui::RichText::new("Done (Esc)")
                                .size(11.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(ThemePalette::ochre_ink())
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(4))
                        .min_size(Vec2::new(0.0, 20.0));
                        if ui.add(exit_btn).clicked() {
                            app.brush_tool = PaintBrushTool::Navigate;
                        }
                    });
                });
            });
    }

    // Top-Right: Non-blocking worker badge (or transient save/export completion toast).
    if app.worker_busy {
        egui::Area::new(egui::Id::unique("hud_worker_status"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(Pos2::new(viewport_rect.right() - margin, viewport_rect.top() + margin))
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(
                            egui::RichText::new(&app.worker_status_label)
                                .monospace()
                                .size(11.0)
                                .color(palette.ink),
                        );
                    });
                });
            });
    } else if let Some((msg, is_error, when)) = &app.status_toast {
        if when.elapsed().as_secs_f32() < 4.5 {
            let accent = if *is_error {
                Color32::from_rgb(0xC9, 0x3B, 0x2B)
            } else {
                palette.blue
            };
            egui::Area::new(egui::Id::unique("hud_status_toast"))
                .order(egui::Order::Middle)
                .pivot(egui::Align2::RIGHT_TOP)
                .fixed_pos(Pos2::new(viewport_rect.right() - margin, viewport_rect.top() + margin))
                .show(ctx, |ui| {
                    hud_frame.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (dot_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                            ui.painter().circle_filled(dot_rect.center(), 3.5, accent);
                            ui.label(
                                egui::RichText::new(msg)
                                    .monospace()
                                    .size(11.0)
                                    .color(palette.ink),
                            );
                        });
                    });
                });
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    // ------------------------------------------------------------------------
    // Bottom-Left: Cursor Telemetry Pill (`COORD`, `ELEV`, `BIOME`)
    // ------------------------------------------------------------------------
    let bottom_left_anchor = Pos2::new(viewport_rect.left() + margin, viewport_rect.bottom() - margin);
    let left_resp = egui::Area::new(egui::Id::unique("hud_cursor_telemetry"))
        .order(egui::Order::Middle)
        .pivot(egui::Align2::LEFT_BOTTOM)
        .fixed_pos(bottom_left_anchor)
        .show(ctx, |ui| {
            hud_frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;

                    let (coord_text, elev_text, biome_text) =
                        if let Some(hit) = app.cursor_telemetry {
                            let rel_elev = hit.elevation_m - app.sea_level_offset_m;
                            let biome_str = if hit.is_lake {
                                format!(
                                    "{} · {:.0}m deep · {:.0} mm/yr",
                                    hit.lake_kind.label(),
                                    hit.lake_depth_m,
                                    hit.rainfall_mm
                                )
                            } else if hit.lake_kind == lithosphere_core::LakeKind::Playa {
                                format!(
                                    "Salt Flat / Playa · {:.0} mm/yr · {}",
                                    hit.rainfall_mm,
                                    hit.lithology.label()
                                )
                            } else if rel_elev > 0.0 {
                                let geo_tag = if hit.wetland_factor > 0.35 {
                                    " · Wetland"
                                } else {
                                    ""
                                };
                                format!(
                                    "{} ({}){} · {:.0} mm/yr · {}",
                                    hit.biome.code(),
                                    hit.biome.name(),
                                    geo_tag,
                                    hit.rainfall_mm,
                                    hit.lithology.label()
                                )
                            } else {
                                let crust_tag = if hit.reef_factor > 0.32 {
                                    "Coral Reef"
                                } else {
                                    match hit.crust_type {
                                        CrustType::Continental => "Shelf",
                                        CrustType::Oceanic => "Ocean",
                                    }
                                };
                                format!(
                                    "{crust_tag} P{:02} · {:.0} Myr · {:.0} mm/yr",
                                    hit.plate_id, hit.crust_age_myr, hit.rainfall_mm
                                )
                            };
                            (
                                format_lat_lon(hit.lat_deg, hit.lon_deg),
                                format!("{:+.0} m  ({:.0} C)", rel_elev, hit.temperature_c),
                                biome_str,
                            )
                        } else {
                            (
                                "--.--° -  ---.--° -".to_string(),
                                "--- m".to_string(),
                                if app.view_mode == ViewMode::Flat {
                                    "Hover map to inspect".to_string()
                                } else {
                                    "Hover globe to inspect".to_string()
                                },
                            )
                        };

                    telemetry_field(ui, palette, "COORD", &coord_text, true);
                    hud_divider(ui, palette);
                    telemetry_field(ui, palette, "ELEV", &elev_text, true);
                    hud_divider(ui, palette);
                    telemetry_field(ui, palette, "SURFACE", &biome_text, true);
                });
            });
        });

    // ------------------------------------------------------------------------
    // Bottom-Left (above Telemetry): Latitude-Aware Cartographic Scale Bar
    // ------------------------------------------------------------------------
    let scale_top_y = {
        let aspect = (viewport_rect.width() / viewport_rect.height()).max(0.1);
        let center_lat = if app.view_mode == ViewMode::Flat {
            if let Some(hit) = app.cursor_telemetry {
                hit.lat_deg.to_radians()
            } else {
                0.0
            }
        } else {
            app.camera.center_lat
        };
        let km_per_px = if app.view_mode == ViewMode::Flat {
            let ext = app.camera.flat_half_extents(aspect, app.flat_projection);
            let rad_per_px = (2.0 * ext.x) / viewport_rect.width().max(1.0);
            rad_per_px * 6371.0 * center_lat.cos().abs().max(0.15)
        } else {
            let alt = (app.camera.distance() - 1.0).max(0.08);
            let visible_rad = alt * 0.92;
            (visible_rad * 6371.0) / viewport_rect.height().max(1.0)
        };
        let target_km = km_per_px * 110.0;
        let nice_steps = [
            10.0_f32, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 2500.0, 5000.0,
        ];
        let bar_km = nice_steps
            .iter()
            .copied()
            .min_by(|a, b| (a - target_km).abs().total_cmp(&(b - target_km).abs()))
            .unwrap_or(500.0);
        let bar_px = (bar_km / km_per_px.max(1e-4)).clamp(46.0, 160.0);
        let scale_anchor = Pos2::new(
            viewport_rect.left() + margin,
            left_resp.response.rect.top() - 8.0,
        );
        let scale_resp = egui::Area::new(egui::Id::unique("hud_scale_bar"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(scale_anchor)
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (bar_rect, _) = ui.allocate_exact_size(
                            Vec2::new(bar_px, 8.0),
                            Sense::hover(),
                        );
                        let p = ui.painter();
                        let seg_w = bar_rect.width() * 0.25;
                        for s in 0..4 {
                            let r = Rect::from_min_max(
                                Pos2::new(bar_rect.left() + s as f32 * seg_w, bar_rect.top()),
                                Pos2::new(bar_rect.left() + (s + 1) as f32 * seg_w, bar_rect.bottom()),
                            );
                            let fill = if s % 2 == 0 { palette.ink } else { palette.card };
                            p.rect_filled(r, 0.0, fill);
                        }
                        p.rect_stroke(
                            bar_rect,
                            0.0,
                            Stroke::new(1.0, palette.ink),
                            egui::StrokeKind::Outside,
                        );
                        ui.label(
                            egui::RichText::new(format!("{:.0} km", bar_km))
                                .monospace()
                                .size(10.0)
                                .strong()
                                .color(palette.ink),
                        );
                    });
                });
            });
        scale_resp.response.rect.top() - 8.0
    };

    // ------------------------------------------------------------------------
    // Floating Britannica-Style Biome Legend (visible ONLY in `Data -> Biomes`)
    // ------------------------------------------------------------------------
    if app.visual_mode == VisualMode::Scientific
        && app.scientific_overlay == ScientificOverlay::KoppenClimate
    {
        let legend_anchor = Pos2::new(
            viewport_rect.left() + margin,
            scale_top_y,
        );
        egui::Area::new(egui::Id::unique("hud_biome_legend"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(legend_anchor)
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("VEGETATION ZONES")
                            .size(9.5)
                            .strong()
                            .color(palette.secondary_text),
                    );
                    ui.add_space(4.0);
                    const LEFT_COL: &[(&str, Color32)] = &[
                        ("Ice Sheet", Color32::from_rgb(0xF4, 0xF7, 0xFA)),
                        ("Tundra", Color32::from_rgb(0x9B, 0x86, 0xBC)),
                        ("Boreal / Taiga", Color32::from_rgb(0x92, 0xA8, 0x53)),
                        ("Montane", Color32::from_rgb(0x76, 0x7E, 0x36)),
                        ("Atlantic Forest", Color32::from_rgb(0x47, 0xB3, 0x62)),
                        ("Central Mixed", Color32::from_rgb(0x86, 0xC7, 0x8E)),
                        ("Eastern Mixed", Color32::from_rgb(0xBA, 0xE0, 0xC4)),
                        ("Subtropical", Color32::from_rgb(0x60, 0xBE, 0x7C)),
                    ];
                    const RIGHT_COL: &[(&str, Color32)] = &[
                        ("Rainforest", Color32::from_rgb(0x1A, 0x7A, 0x43)),
                        ("Monsoon", Color32::from_rgb(0x2D, 0x9E, 0x59)),
                        ("Savanna", Color32::from_rgb(0xE5, 0xB5, 0x58)),
                        ("Mediterranean", Color32::from_rgb(0xF3, 0x93, 0x25)),
                        ("Grass Steppe", Color32::from_rgb(0xF3, 0xF5, 0xD8)),
                        ("Semidesert", Color32::from_rgb(0xFB, 0xE0, 0x7B)),
                        ("Cold Desert", Color32::from_rgb(0xF7, 0xD7, 0xB9)),
                        ("Hot Desert", Color32::from_rgb(0xE8, 0x9B, 0x5B)),
                    ];
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 12.0;
                        for col in [LEFT_COL, RIGHT_COL] {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.5;
                                for &(name, swatch) in col {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        let (r, _) = ui.allocate_exact_size(
                                            Vec2::new(13.0, 9.0),
                                            Sense::hover(),
                                        );
                                        ui.painter().rect_filled(r, CornerRadius::same(2), swatch);
                                        ui.painter().rect_stroke(
                                            r,
                                            CornerRadius::same(2),
                                            Stroke::new(1.0, palette.ink),
                                            egui::StrokeKind::Inside,
                                        );
                                        ui.label(
                                            egui::RichText::new(name)
                                                .size(10.5)
                                                .color(palette.ink),
                                        );
                                    });
                                }
                            });
                        }
                    });
                });
            });
    }

    // ------------------------------------------------------------------------
    // Bottom-Right: View Switcher (`Auto | Globe | Flat`) & Zoom Controls
    // ------------------------------------------------------------------------
    let bottom_right_anchor =
        Pos2::new(viewport_rect.right() - margin, viewport_rect.bottom() - margin);
    let right_resp = egui::Area::new(egui::Id::unique("hud_view_controls"))
        .order(egui::Order::Middle)
        .pivot(egui::Align2::RIGHT_BOTTOM)
        .fixed_pos(bottom_right_anchor)
        .show(ctx, |ui| {
            hud_frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;

                    for mode in [ViewMode::Auto, ViewMode::Globe, ViewMode::Flat] {
                        let active = app.view_mode == mode;
                        let resp = toggle_chip(ui, palette, mode.label(), active);
                        let tip = match mode {
                            ViewMode::Auto => {
                                "Auto: 3D Globe zooms smoothly into Flat Web Mercator"
                            }
                            ViewMode::Globe => "Lock 3D Globe view",
                            ViewMode::Flat => {
                                "Lock Flat 2D map (Mercator, Equirectangular, Robinson, Mollweide)"
                            }
                        };
                        if resp.on_hover_text(tip).clicked() {
                            app.set_view_mode(mode);
                        }
                    }

                    hud_divider(ui, palette);

                    if small_icon_btn(ui, palette, "-").on_hover_text("Zoom Out").clicked() {
                        app.camera.zoom_by(-0.55);
                    }
                    ui.label(
                        egui::RichText::new(format!("{:.2}x", app.camera.zoom))
                            .monospace()
                            .size(11.5)
                            .strong()
                            .color(palette.ink),
                    );
                    if small_icon_btn(ui, palette, "+").on_hover_text("Zoom In").clicked() {
                        app.camera.zoom_by(0.55);
                    }
                    if small_icon_btn(ui, palette, "R")
                        .on_hover_text("Reset Camera Framing (or double-click viewport)")
                        .clicked()
                    {
                        app.camera.reset_for_mode(app.view_mode);
                    }
                });
            });
        });

    // Stacked Projection Pill directly above Bottom-Right HUD (Flat projections or Auto morph status).
    let right_top_y = right_resp.response.rect.top() - 8.0;
    let morph_t = app.camera.morph_t(app.view_mode);
    let mut upper_right_rect: Option<Rect> = None;

    if app.view_mode == ViewMode::Flat {
        let proj_resp = egui::Area::new(egui::Id::unique("hud_flat_projection_bar"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::RIGHT_BOTTOM)
            .fixed_pos(Pos2::new(viewport_rect.right() - margin, right_top_y))
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(
                            egui::RichText::new("PROJ")
                                .size(9.5)
                                .strong()
                                .color(palette.secondary_text),
                        );
                        for proj in FlatProjection::ALL {
                            let active = app.flat_projection == proj;
                            if toggle_chip(ui, palette, proj.short_label(), active)
                                .on_hover_text(proj.label())
                                .clicked()
                            {
                                app.set_flat_projection(proj);
                            }
                        }
                    });
                });
            });
        let frame_top_y = proj_resp.response.rect.top() - 8.0;
        let frame_resp = egui::Area::new(egui::Id::unique("hud_flat_frame_bar"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::RIGHT_BOTTOM)
            .fixed_pos(Pos2::new(viewport_rect.right() - margin, frame_top_y))
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(
                            egui::RichText::new("FRAME")
                                .size(9.5)
                                .strong()
                                .color(palette.secondary_text),
                        );

                        if ochre_action_button(ui, palette, "Adjust Frame")
                            .on_hover_text(
                                "Automatically shift the map seam into the widest ocean gap to keep landmasses intact in the center",
                            )
                            .clicked()
                        {
                            app.auto_adjust_flat_frame();
                        }

                        hud_divider(ui, palette);

                        let step_deg = if ui.input(|i| i.modifiers.shift) {
                            5.0
                        } else {
                            15.0
                        };
                        if small_icon_btn(ui, palette, "<")
                            .on_hover_text("Shift central meridian West (-15°, Shift: -5°)")
                            .clicked()
                        {
                            app.nudge_flat_central_meridian_deg(-step_deg);
                        }

                        let mut meridian_deg = app.flat_central_meridian_rad.to_degrees();
                        let drag_resp = ui
                            .add(
                                egui::DragValue::new(&mut meridian_deg)
                                    .range(-180.0..=180.0)
                                    .speed(0.5)
                                    .custom_formatter(|v, _| {
                                        LithosphereApp::format_central_meridian(
                                            (v as f32).to_radians(),
                                        )
                                    }),
                            )
                            .on_hover_text(
                                "Drag or click to manually set the central meridian (-180°..+180°)",
                            );
                        if drag_resp.changed() {
                            app.set_flat_central_meridian(meridian_deg.to_radians(), false);
                        }

                        if small_icon_btn(ui, palette, ">")
                            .on_hover_text("Shift central meridian East (+15°, Shift: +5°)")
                            .clicked()
                        {
                            app.nudge_flat_central_meridian_deg(step_deg);
                        }

                        let is_shifted = app.flat_central_meridian_rad.abs() > 1e-4;
                        if toggle_chip(ui, palette, "0°", !is_shifted)
                            .on_hover_text("Reset central meridian to 0° Prime Meridian")
                            .clicked()
                        {
                            app.reset_flat_central_meridian();
                        }
                    });
                });
            });
        upper_right_rect = Some(proj_resp.response.rect.union(frame_resp.response.rect));
    } else if app.view_mode == ViewMode::Auto && morph_t > 0.001 {
        let status = if morph_t >= 0.999 {
            "Web Mercator (EPSG:3857)".to_string()
        } else {
            format!("Morph {:.0}% -> Mercator", morph_t * 100.0)
        };
        let morph_resp = egui::Area::new(egui::Id::unique("hud_morph_status"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::RIGHT_BOTTOM)
            .fixed_pos(Pos2::new(viewport_rect.right() - margin, right_top_y))
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(status)
                            .monospace()
                            .size(11.0)
                            .color(palette.blue),
                    );
                });
            });
        upper_right_rect = Some(morph_resp.response.rect);
    }

    // ------------------------------------------------------------------------
    // Bottom-Center: Compact Tectonics Playback Bar
    // Visible in `Planet` tab OR whenever tectonics is actively playing.
    // Stacking depends strictly on viewport width (never cursor telemetry text width)
    // so hovering over different biomes never causes vertical jitter.
    // ------------------------------------------------------------------------
    if app.active_stage == ActiveStage::Planet || app.tectonics_playing {
        let bottom_row_height = right_resp.response.rect.height().max(40.0);
        let must_stack = stack_tectonics_bar || viewport_rect.width() < 1240.0;

        let mut center_y = if must_stack {
            viewport_rect.bottom() - margin - bottom_row_height - 10.0
        } else {
            viewport_rect.bottom() - margin
        };

        if must_stack
            && let Some(ur) = upper_right_rect
            && (viewport_rect.center().x + 175.0) > (ur.left() - 10.0)
        {
            center_y = ur.top() - 8.0;
        }
        let center_anchor = Pos2::new(viewport_rect.center().x, center_y);

        egui::Area::new(egui::Id::unique("hud_tectonics_bar"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::CENTER_BOTTOM)
            .fixed_pos(center_anchor)
            .show(ctx, |ui| {
                hud_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;

                        let frozen = app.world.tectonics.frozen;
                        ui.add_enabled_ui(!frozen, |ui| {
                            let play_label = if app.tectonics_playing { "Pause" } else { "Play" };
                            if ochre_action_button(ui, palette, play_label)
                                .on_hover_text("Play / Pause plate drift (Space)")
                                .clicked()
                            {
                                app.tectonics_playing = !app.tectonics_playing;
                            }

                            let step_label =
                                if (app.dt_myr_setting - app.dt_myr_setting.round()).abs() < 0.05 {
                                    format!("+{:.0} Myr", app.dt_myr_setting)
                                } else {
                                    format!("+{:.1} Myr", app.dt_myr_setting)
                                };
                            if ochre_action_button(ui, palette, &step_label)
                                .on_hover_text("Advance plate tectonics by one step")
                                .clicked()
                            {
                                app.step_tectonics_once(app.dt_myr_setting);
                            }
                        });

                        hud_divider(ui, palette);

                        ui.label(
                            egui::RichText::new(format!("{:.1} Myr", app.world.physical.age_myr))
                                .monospace()
                                .size(12.0)
                                .strong()
                                .color(palette.ink),
                        );

                        let status = app.world.tectonics.status;
                        let (badge_fill, badge_stroke, badge_text) = match status {
                            WilsonStatus::NnrActive => (palette.input, palette.blue, palette.blue),
                            WilsonStatus::Suturing | WilsonStatus::Rifting => {
                                (palette.ochre, palette.ink, ThemePalette::ochre_ink())
                            }
                            WilsonStatus::Frozen => {
                                (palette.input, palette.secondary_text, palette.secondary_text)
                            }
                        };
                        egui::Frame::NONE
                            .fill(badge_fill)
                            .stroke(Stroke::new(1.2, badge_stroke))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(status.label())
                                        .monospace()
                                        .size(10.5)
                                        .strong()
                                        .color(badge_text),
                                );
                            });
                    });
                });
            });
    }
}

fn telemetry_field(
    ui: &mut egui::Ui,
    palette: ThemePalette,
    label: &str,
    value: &str,
    monospace: bool,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.add(
            egui::Label::new(
                egui::RichText::new(label)
                    .size(9.0)
                    .strong()
                    .color(palette.secondary_text),
            )
            .wrap_mode(egui::TextWrapMode::Extend),
        );
        let mut rt = egui::RichText::new(value).size(11.5).color(palette.ink);
        if monospace {
            rt = rt.monospace();
        }
        ui.add(egui::Label::new(rt).wrap_mode(egui::TextWrapMode::Extend));
    });
}

fn hud_divider(ui: &mut egui::Ui, palette: ThemePalette) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(2.0, 20.0), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.center().x, rect.top() + 2.0),
            Pos2::new(rect.center().x, rect.bottom() - 2.0),
        ],
        palette.subtle_stroke(),
    );
}

fn small_icon_btn(ui: &mut egui::Ui, palette: ThemePalette, text: &str) -> egui::Response {
    let btn = egui::Button::new(
        egui::RichText::new(text)
            .monospace()
            .strong()
            .size(11.5)
            .color(palette.ink),
    )
    .fill(palette.input)
    .stroke(palette.ink_stroke())
    .corner_radius(CornerRadius::same(5))
    .min_size(Vec2::new(23.0, 23.0));
    ui.add(btn)
}

fn draw_brand_emblem(painter: &egui::Painter, rect: Rect, palette: ThemePalette) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.44;
    let stroke = Stroke::new(1.5, palette.ink);

    painter.circle_filled(c, r, palette.ochre);
    painter.circle_stroke(c, r, stroke);
    painter.line_segment([Pos2::new(c.x - r, c.y), Pos2::new(c.x + r, c.y)], stroke);
    painter.line_segment([Pos2::new(c.x, c.y - r), Pos2::new(c.x, c.y + r)], stroke);
}
