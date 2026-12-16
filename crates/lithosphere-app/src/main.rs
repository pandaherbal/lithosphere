//! Lithosphere Desktop Application bootstrap (`eframe` + `eframe::wgpu` + `egui`).

mod app;
mod camera;
mod labels;
mod renderer;
mod tools;
mod transect;
mod ui;
mod wind;

use app::LithosphereApp;
use eframe::egui;

fn main() -> eframe::Result {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Lithosphere — Planetary Cartography Studio")
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([860.0, 560.0]),
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: 32,
        centered: true,
        ..Default::default()
    };

    eframe::run_native(
        "Lithosphere",
        native_options,
        Box::new(|cc| Ok(Box::new(LithosphereApp::new(cc)))),
    )
}
