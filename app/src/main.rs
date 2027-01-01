#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // no console behind the window

use eframe::egui;

fn main() -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).expect("the icon is part of the program");
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("Video Model Compressor").with_app_id("vmc-studio").with_icon(icon).with_inner_size([1120.0, 800.0]).with_min_inner_size([720.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native("vmc-studio", options, Box::new(|cc| {
        let mut app = vmc_studio::app::Studio::new(&cc.egui_ctx, vmc_studio::app::config_file());
        app.look_for_comfy();
        Ok(Box::new(app))
    }))
}
