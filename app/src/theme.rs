//! Colours, text sizes and the few building blocks that all pages share.
use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Pos2, Response, RichText, Stroke, TextStyle, Theme, Ui, Vec2, Visuals, vec2};

pub const PAGE_WIDTH: f32 = 780.0;

#[derive(Clone, Copy)]
pub struct Palette {
    pub back: Color32,
    pub side: Color32,
    pub card: Color32,
    pub field: Color32,
    pub line: Color32,
    pub text: Color32,
    pub soft: Color32,
    pub accent: Color32,
    pub on_accent: Color32,
    pub tint: Color32,
    pub warn: Color32,
    pub bad: Color32,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

const DARK: Palette = Palette { back: rgb(0x101418), side: rgb(0x0B0E11), card: rgb(0x1A2026), field: rgb(0x0E1215), line: rgb(0x6B7883), text: rgb(0xEEF2F5), soft: rgb(0xAEB9C2),
                                accent: rgb(0x6EE7A8), on_accent: rgb(0x0C1411), tint: rgb(0x1B3A2C), warn: rgb(0xF5C04E), bad: rgb(0xFF9A8F) };
const LIGHT: Palette = Palette { back: rgb(0xF5F7F6), side: rgb(0xE9EEEB), card: rgb(0xFFFFFF), field: rgb(0xFFFFFF), line: rgb(0x7A8780), text: rgb(0x16201B), soft: rgb(0x4C5A53),
                                 accent: rgb(0x0B6B47), on_accent: rgb(0xFFFFFF), tint: rgb(0xD5EEE1), warn: rgb(0x7A5200), bad: rgb(0xB3261E) };

pub fn palette(ui: &Ui) -> Palette {
    if ui.visuals().dark_mode { DARK } else { LIGHT }
}

pub fn install(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    for (name, bytes) in [("Inter", &include_bytes!("../assets/Inter-Regular.ttf")[..]), ("InterSemiBold", &include_bytes!("../assets/Inter-SemiBold.ttf")[..])] {
        fonts.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
    }
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    fonts.families.insert(FontFamily::Proportional, ["Inter".to_owned()].into_iter().chain(fallback.clone()).collect());
    fonts.families.insert(bold(), ["InterSemiBold".to_owned()].into_iter().chain(fallback).collect());
    ctx.set_fonts(fonts);
    for (theme, p, base) in [(Theme::Dark, DARK, Visuals::dark()), (Theme::Light, LIGHT, Visuals::light())] {
        ctx.style_mut_of(theme, |s| {
            s.text_styles = [(TextStyle::Small, FontId::proportional(13.5)), (TextStyle::Body, FontId::proportional(15.5)), (TextStyle::Button, FontId::proportional(15.5)),
                             (TextStyle::Heading, FontId::new(28.0, bold())), (TextStyle::Monospace, FontId::monospace(13.0))].into();
            s.spacing.item_spacing = vec2(10.0, 10.0);
            s.spacing.button_padding = vec2(14.0, 8.0);
            s.spacing.interact_size.y = 36.0; // big enough to hit easily
            s.spacing.icon_width = 20.0;
            s.spacing.icon_width_inner = 12.0;
            s.spacing.slider_width = 380.0;
            let mut v = base;
            v.panel_fill = p.back;
            v.window_fill = p.card;
            v.window_stroke = Stroke::new(1.0, p.line);
            v.window_corner_radius = CornerRadius::same(14);
            v.extreme_bg_color = p.field;
            v.faint_bg_color = p.side;
            v.hyperlink_color = p.accent;
            v.warn_fg_color = p.warn;
            v.error_fg_color = p.bad;
            v.weak_text_color = Some(p.soft);
            v.selection.bg_fill = p.accent.gamma_multiply(0.35);
            v.selection.stroke = Stroke::new(2.0, p.accent); // also the ring around what the keyboard is on
            for (w, edge, width) in [(&mut v.widgets.noninteractive, p.line.gamma_multiply(0.45), 1.0), (&mut v.widgets.inactive, p.line, 1.0), (&mut v.widgets.hovered, p.accent, 1.5),
                                     (&mut v.widgets.active, p.accent, 2.0), (&mut v.widgets.open, p.accent, 1.5)] {
                w.corner_radius = CornerRadius::same(9);
                w.bg_stroke = Stroke::new(width, edge);
                w.fg_stroke = Stroke::new(1.5, p.text);
                w.weak_bg_fill = p.card;
                w.bg_fill = p.field;
                w.expansion = 0.0;
            }
            v.widgets.hovered.weak_bg_fill = p.tint;
            v.widgets.active.weak_bg_fill = p.tint;
            v.slider_trailing_fill = true;
            v.widgets.inactive.bg_fill = if v.dark_mode { rgb(0x3A444D) } else { rgb(0xC9D3CD) };
            s.visuals = v;
        });
    }
}

pub fn bold() -> FontFamily {
    FontFamily::Name("bold".into())
}

pub fn strong(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, bold()))
}

pub fn soft(ui: &mut Ui, text: impl Into<String>) -> Response {
    let color = palette(ui).soft;
    ui.label(RichText::new(text).color(color))
}

pub fn title(ui: &mut Ui, text: &str, about: &str) {
    ui.add_space(8.0);
    ui.heading(text);
    soft(ui, about);
    ui.add_space(8.0);
}

pub fn card<R>(ui: &mut Ui, heading: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    let p = palette(ui);
    let out = egui::Frame::new().fill(p.card).stroke(Stroke::new(1.0, p.line.gamma_multiply(0.35))).corner_radius(14).inner_margin(Margin::same(20)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if !heading.is_empty() {
            ui.label(strong(heading, 18.0));
        }
        add(ui)
    });
    ui.add_space(6.0);
    out.inner
}

/// The one button on a page that moves things on.
pub fn primary(ui: &mut Ui, enabled: bool, text: &str) -> Response {
    let p = palette(ui);
    let (fill, ink) = if enabled { (p.accent, p.on_accent) } else { (p.line.gamma_multiply(0.25), p.soft) };
    ui.add_enabled(enabled, egui::Button::new(strong(text, 16.0).color(ink)).fill(fill).min_size(Vec2::new(150.0, 44.0)))
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mark {
    Good,
    Warn,
    Bad,
}

/// Draws the sign of a status. Every one has its own shape, for people who do not see the colour.
pub fn sign(painter: &egui::Painter, center: Pos2, mark: Mark, p: Palette) {
    let color = match mark {
        Mark::Good => p.accent,
        Mark::Warn => p.warn,
        Mark::Bad => p.bad,
    };
    let ink = Stroke::new(2.0, p.on_accent);
    let line = |points: &[(f32, f32)]| { painter.line(points.iter().map(|&(x, y)| center + vec2(x, y)).collect(), ink); };
    match mark {
        Mark::Good => {
            painter.circle_filled(center, 9.0, color);
            line(&[(-4.0, 0.5), (-1.2, 3.3), (4.2, -3.0)]);
        }
        Mark::Warn => {
            painter.add(egui::Shape::convex_polygon(vec![center + vec2(0.0, -9.5), center + vec2(10.5, 8.5), center + vec2(-10.5, 8.5)], color, Stroke::NONE));
            line(&[(0.0, -3.5), (0.0, 2.5)]);
            painter.circle_filled(center + vec2(0.0, 5.6), 1.3, p.on_accent);
        }
        Mark::Bad => {
            painter.rect_filled(egui::Rect::from_center_size(center, Vec2::splat(17.0)), 4.0, color);
            line(&[(-3.5, -3.5), (3.5, 3.5)]);
            line(&[(-3.5, 3.5), (3.5, -3.5)]);
        }
    }
}

/// A line with a sign in front.
pub fn status(ui: &mut Ui, mark: Mark, text: impl Into<String>) {
    let p = palette(ui);
    ui.horizontal_top(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(22.0, 20.0), egui::Sense::hover());
        sign(ui.painter(), rect.center(), mark, p);
        ui.add(egui::Label::new(text.into()).wrap());
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Contrast as in the WCAG rules
    fn contrast(a: Color32, b: Color32) -> f32 {
        let light = |c: Color32| {
            let f = |v: u8| { let v = f32::from(v) / 255.0; if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) } };
            0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
        };
        let (x, y) = (light(a), light(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }

    #[test]
    fn text_is_easy_to_read_in_both_looks() {
        for p in [DARK, LIGHT] {
            for back in [p.back, p.side, p.card, p.field] {
                for ink in [p.text, p.soft, p.accent, p.warn, p.bad] {
                    assert!(contrast(ink, back) >= 4.5, "{ink:?} on {back:?}: {:.1}", contrast(ink, back));
                }
                assert!(contrast(p.line, back) >= 3.0, "the edge of a field on {back:?}");
            }
            assert!(contrast(p.on_accent, p.accent) >= 4.5);
            assert!(contrast(p.text, p.tint) >= 4.5);
        }
    }
}
