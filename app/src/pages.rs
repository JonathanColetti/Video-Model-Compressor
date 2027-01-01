//! The five pages, in the order in which a user needs them.
use std::path::Path;

use eframe::egui::{self, Color32, RichText, Sense, Stroke, TextEdit, Ui, vec2};

use crate::app::{Check, Page, Pick, Studio};
use crate::compare::{self, Still};
use crate::job::Kind;
use crate::prompts;
use crate::python;
use crate::store::{Cut, ModelId, free_space, gigabytes};
use crate::theme::{Mark, card, palette, primary, soft, status, strong, title};

const HIGH_RISK: f32 = 15.0; // percent. Above it, the kind of video is worth a closer look

impl Studio {
    pub(crate) fn show_page(&mut self, ui: &mut Ui) {
        match self.page {
            Page::Model => self.model_page(ui),
            Page::Protect => self.protect_page(ui),
            Page::Shrink => self.shrink_page(ui),
            Page::Compare => self.compare_page(ui),
            Page::Save => self.save_page(ui),
        }
    }

    fn next(&mut self, ui: &mut Ui, page: Page) {
        ui.add_space(6.0);
        if primary(ui, true, &format!("Next: {}", page.name())).clicked() {
            self.page = page;
        }
    }

    // ---- 1. Model ----

    fn model_page(&mut self, ui: &mut Ui) {
        title(ui, "Which model?", "Pick the video model that you want to make smaller.");
        ui.add_enabled_ui(!self.project.started, |ui| {
            if let Some(i) = choices(ui, &ModelId::ALL.map(|m| (self.plan.model == m, m.title(), m.about()))) {
                self.plan.model = ModelId::ALL[i];
            }
        });
        ui.add_space(6.0);
        card(ui, "Project", |ui| {
            soft(ui, "Everything is kept in one folder, so you can stop and go on later.");
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(self.project.folder.to_string_lossy()).truncate());
            });
            if ui.add_enabled(!self.busy(), egui::Button::new("Open or start another project…")).clicked() {
                self.pick(ui.ctx(), Pick::Project);
            }
            if self.project.started {
                soft(ui, "This project has begun, so its model and kinds of video are fixed. Start another project to change them.");
            }
        });
        self.computer_card(ui);
        self.files_card(ui);
        self.next(ui, Page::Protect);
    }

    fn computer_card(&mut self, ui: &mut Ui) {
        card(ui, "Your computer", |ui| {
            let model = self.plan.model;
            let mut install = false;
            match &self.check {
                Check::Waiting(_) => {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new().size(18.0));
                        ui.label("Checking. This takes a few seconds.");
                    });
                }
                Check::Failed(why) => {
                    status(ui, Mark::Bad, why.as_str());
                    install = true;
                }
                Check::Done(found) => {
                    for (name, memory) in &found.cards {
                        status(ui, Mark::Good, format!("{name}, {} of memory", gigabytes(*memory)));
                    }
                    if found.torch.is_some() && found.cards.is_empty() {
                        status(ui, Mark::Bad, "No NVIDIA graphics card that PyTorch can use. Making a model smaller needs one.");
                    }
                    if found.installed(model) {
                        status(ui, Mark::Good, format!("The compression tool is installed (Python {})", found.python));
                    } else {
                        status(ui, Mark::Warn, "The compression tool is not installed yet.");
                        install = true;
                    }
                    if !found.ffmpeg {
                        status(ui, Mark::Bad, "FFmpeg is missing. It reads and writes the videos.");
                        let command = if cfg!(windows) { "winget install Gyan.FFmpeg" } else { "sudo apt install ffmpeg" };
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Run this in a terminal, then check again:");
                            ui.label(RichText::new(command).monospace());
                            if ui.button("Copy command").clicked() {
                                ui.ctx().copy_text(command.into());
                            }
                        });
                    }
                }
            }
            ui.horizontal_wrapped(|ui| {
                if install && primary(ui, !self.busy(), "Install the tool").clicked() {
                    self.settings.python.clear(); // from now on our own Python
                    let steps = python::install(&self.plan, &self.settings);
                    self.start(ui.ctx(), Kind::Install, steps);
                }
                if ui.add_enabled(!matches!(self.check, Check::Waiting(_)), egui::Button::new("Check again")).clicked() {
                    self.check_again(ui.ctx());
                }
            });
            if install {
                soft(ui, format!("This downloads about 4 GB into {} and changes nothing else. It needs Python 3.10 or newer.", python::home().display()));
            }
            ui.collapsing("Advanced", |ui| {
                let label = ui.label("Use another Python");
                let used = self.python().to_string_lossy().into_owned();
                ui.add(TextEdit::singleline(&mut self.settings.python).hint_text(used).desired_width(f32::INFINITY)).labelled_by(label.id);
                ui.horizontal(|ui| {
                    let label = ui.label("Graphics cards to use at the same time");
                    ui.add(egui::DragValue::new(&mut self.plan.gpus).range(1..=16)).labelled_by(label.id);
                });
                ui.horizontal(|ui| {
                    let label = ui.label("Memory to use on each card, in GB");
                    ui.add(egui::DragValue::new(&mut self.plan.card_gb).range(4.0..=192.0).speed(0.5)).labelled_by(label.id);
                });
                soft(ui, "More memory is faster. The card memory is fixed once a project has begun.");
            });
        });
    }

    /// One folder to choose. The app finds what is in it and gets the rest.
    fn files_card(&mut self, ui: &mut Ui) {
        let model = self.plan.model;
        card(ui, &format!("Get {}", model.title()), |ui| {
            let (key, label, about) = model.home();
            self.folder_field(ui, key, label, about);
            if self.settings.home(model).is_some() || model.keys().iter().all(|k| self.settings.folder(model, k).is_some()) {
                for part in model.parts() {
                    if self.settings.has(model, part) { status(ui, Mark::Good, part.name) } else { status(ui, Mark::Warn, format!("{}: not there yet", part.name)) }
                }
                if !self.settings.has_all(model) {
                    self.download_button(ui);
                }
            }
            ui.collapsing("My files are in other folders", |ui| {
                soft(ui, "Leave these empty to use the folder above.");
                for key in model.keys() {
                    let label = match key {
                        "nodes_dir" => "MAGI-2-ComfyUI folder",
                        "models_dir" => "Folder with the models",
                        "code_dir" => "LingBot-Video code",
                        _ => "LingBot-Video model",
                    };
                    self.folder_field(ui, key, label, "");
                }
            });
            if model == ModelId::Magi2 {
                ui.horizontal_wrapped(|ui| {
                    soft(ui, "Thanks to");
                    ui.hyperlink_to("Alissonerdx", "https://github.com/alisson-anjos/MAGI-2-ComfyUI");
                    soft(ui, "for the 113 GB version and the program that runs it.");
                });
            }
        });
    }

    fn folder_field(&mut self, ui: &mut Ui, key: &'static str, label: &str, about: &str) {
        let name = ui.label(strong(label, 15.5));
        if !about.is_empty() {
            soft(ui, about);
        }
        let value = self.settings.folders.entry(key.to_owned()).or_default();
        let mut browse = false;
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 110.0).max(120.0);
            ui.add(TextEdit::singleline(value).desired_width(width).hint_text("No folder chosen")).labelled_by(name.id);
            let button = ui.button("Browse…");
            button.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::Button, true, format!("Browse for the {label}")));
            browse = button.clicked();
        });
        ui.add_space(4.0);
        if browse {
            self.pick(ui.ctx(), Pick::Setting(key));
        }
    }

    fn download_button(&mut self, ui: &mut Ui) {
        let model = self.plan.model;
        let all = model.download_gb();
        let free = model.keys().last().and_then(|k| self.settings.folder(model, k)).and_then(|f| free_space(&f));
        let installed = self.found().is_some_and(|f| f.tool && f.torch.is_some());
        if primary(ui, installed && !self.busy(), "Download what is missing").clicked() {
            let steps = python::download(&self.python(), model, &self.settings);
            self.start(ui.ctx(), Kind::Download, steps);
        }
        if !installed {
            soft(ui, "First install the tool, under \"Your computer\".");
        }
        soft(ui, format!("Up to {all} GB. You can stop at any time, and it goes on where it was."));
        if let Some(free) = free {
            // files that are there already count as used, so this is a warning and not a stop
            if free < all * 1_000_000_000 {
                status(ui, Mark::Warn, format!("Only {} free there.", gigabytes(free)));
            } else {
                soft(ui, format!("{} free there.", gigabytes(free)));
            }
        }
    }

    // ---- 2. What to protect ----

    fn protect_page(&mut self, ui: &mut Ui) {
        title(ui, "What should stay good?", "The app makes a few videos of each kind, sees which parts of the model they use, and removes the parts that work least.");
        let fixed = self.project.started;
        if fixed {
            status(ui, Mark::Warn, "This project has begun, so its kinds of video are fixed.");
        }
        ui.add_enabled_ui(!fixed, |ui| {
            card(ui, "Kinds of video", |ui| {
                soft(ui, "Keep them all for a model that can do a bit of everything. What you leave out may get worse.");
                let sound = self.plan.model.has_sound();
                let shown: Vec<_> = prompts::groups().iter().filter(|g| sound || !g.needs_sound).collect();
                let count = if ui.available_width() > 620.0 { 3 } else { 2 };
                for row in shown.chunks(count) {
                    ui.columns(count, |columns| {
                        for (ui, g) in columns.iter_mut().zip(row) {
                            let mut on = self.plan.protect.contains(g.id);
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 0.0;
                                ui.spacing_mut().interact_size.y = 26.0;
                                if ui.checkbox(&mut on, strong(g.title, 15.5)).changed() {
                                    if on { self.plan.protect.insert(g.id.into()); } else { self.plan.protect.remove(g.id); }
                                }
                                ui.horizontal(|ui| {
                                    ui.add_space(24.0);
                                    let color = palette(ui).soft;
                                    ui.add(egui::Label::new(RichText::new(g.about).color(color).small()).wrap());
                                });
                                ui.add_space(6.0);
                            });
                        }
                    });
                }
            });
            card(ui, "Your own videos", |ui| {
                let label = ui.label("Write one prompt per line, just like you would for the model.");
                ui.add(TextEdit::multiline(&mut self.plan.own_prompts).desired_rows(5).desired_width(f32::INFINITY)
                    .hint_text("A chef slices a tomato, close-up, kitchen sounds.\nA barista pours milk into a cup.")).labelled_by(label.id);
                if !self.plan.own_prompts.trim().is_empty() {
                    ui.horizontal(|ui| {
                        let label = ui.label("Name for these videos");
                        ui.add(TextEdit::singleline(&mut self.plan.own_type).desired_width(200.0)).labelled_by(label.id);
                    });
                    soft(ui, "Every third one is kept apart, to test the smaller model on something new.");
                }
            });
        });
        let all = prompts::build(&self.plan);
        let test = all.iter().filter(|p| p.usage == "test").count();
        if !fixed {
            ui.label(format!("{} videos in all: {} to choose with, {test} to test.", all.len(), all.len() - test));
        }
        self.next(ui, Page::Shrink);
    }

    // ---- 3. Make it smaller ----

    fn shrink_page(&mut self, ui: &mut Ui) {
        title(ui, "Make it smaller", "Choose how much to remove and how carefully to look.");
        let busy = self.busy();
        ui.add_enabled_ui(!busy, |ui| {
            card(ui, "How much?", |ui| {
                let label = ui.label(strong(format!("Remove {}% of the experts", self.plan.drop), 24.0));
                let slider = ui.add(egui::Slider::new(&mut self.plan.drop, 5..=50).step_by(5.0).show_value(false)).labelled_by(label.id);
                slider.widget_info(|| egui::WidgetInfo::slider(true, f64::from(self.plan.drop), "Percent of the experts to remove"));
                match self.plan.drop {
                    ..=25 => status(ui, Mark::Good, "25% worked well in our own tests. Less is safer."),
                    30..=35 => status(ui, Mark::Warn, "More than we have tested. Look closely at the result."),
                    _ => status(ui, Mark::Warn, "A lot. Expect visible mistakes."),
                }
                soft(ui, "Experts are small parts of the model. Each one only works on some videos, so some of them can go.");
            });
            card(ui, "How carefully?", |ui| {
                let careful = self.plan.careful;
                if let Some(i) = choices(ui, &[(!careful, "Quick", "Removes the experts that work least. Takes seconds once the videos are made."),
                                              (careful, "Careful", "Tries many combinations and keeps the one that changes the videos least. Can take hours.")]) {
                    self.plan.careful = i == 1;
                }
                if self.plan.careful {
                    ui.horizontal(|ui| {
                        let label = ui.label("Combinations to try");
                        ui.add(egui::DragValue::new(&mut self.plan.trials).range(12..=1000).speed(1.0)).labelled_by(label.id);
                        soft(ui, "We used 60 and more.");
                    });
                }
            });
        });
        let name = self.plan.cut_name();
        let made = self.project.cut(&name).is_some();
        let videos = if self.project.started { self.project.videos } else { prompts::build(&self.plan).len() };
        let left = videos.saturating_sub(self.project.recorded);
        if left > 0 {
            soft(ui, format!("First the app makes {left} videos with the full model. That is the slow part, and it only happens once per project. You can stop at any time."));
        }
        let missing = self.missing();
        for text in &missing {
            status(ui, Mark::Warn, text.as_str());
        }
        if made && left == 0 {
            status(ui, Mark::Good, "You already have this one.");
            self.next(ui, Page::Compare);
        } else {
            let text = if self.project.started && left > 0 { "Go on" } else { "Start" };
            if primary(ui, missing.is_empty() && !busy, text).clicked() {
                self.start_shrink(ui.ctx());
            }
        }
    }

    // ---- 4. Compare ----

    fn compare_page(&mut self, ui: &mut Ui) {
        title(ui, "Is it still good?", "Look at the same videos before and after.");
        let Some(cut) = self.choose_cut(ui) else { return };
        card(ui, "Where it could get worse", |ui| {
            if cut.risks.iter().all(|r| r.worst.is_empty()) {
                soft(ui, "Not measured for this one.");
                return;
            }
            soft(ui, "How much of the work in the worst test video was done by removed experts. It is a hint where to look, not visible damage.");
            for risk in &cut.risks {
                let worst = risk.worst.iter().copied().fold(0.0, f32::max);
                risk_row(ui, &risk.kind, (!risk.worst.is_empty()).then_some(worst));
            }
        });
        let tests = self.project.tests;
        if cut.pairs.len() < tests {
            card(ui, "Test videos", |ui| {
                ui.label(format!("{} of {tests} test videos are made with the smaller model.", cut.pairs.len()));
                let ready = !self.busy() && self.found().is_some_and(|f| f.ready(self.plan.model));
                if primary(ui, ready, if cut.pairs.is_empty() { "Make the test videos" } else { "Make the others" }).clicked() {
                    let steps = python::preview(&self.python(), &self.plan, &self.project, &cut.name);
                    self.start(ui.ctx(), Kind::Preview, steps);
                }
            });
        }
        if !cut.pairs.is_empty() {
            ui.horizontal_wrapped(|ui| {
                if primary(ui, true, "Play side by side").on_hover_text("Opens a page in your browser").clicked() {
                    match compare::write_page(&self.project.folder, &cut) {
                        Ok(page) => self.open(&page),
                        Err(e) => self.problem = Some(format!("The page could not be written: {e}")),
                    }
                }
                soft(ui, "Opens in your browser, with every pair playing together.");
            });
            for pair in &cut.pairs {
                card(ui, "", |ui| {
                    ui.label(strong(prompts::title(&pair.kind), 16.0));
                    ui.add(egui::Label::new(RichText::new(&pair.text).color(palette(ui).soft)).truncate()).on_hover_text(&pair.text);
                    ui.columns(2, |columns| {
                        for (ui, (name, video)) in columns.iter_mut().zip([("Before", &pair.before), ("After", &pair.after)]) {
                            self.video(ui, name, &pair.name, video);
                        }
                    });
                });
            }
        }
        self.next(ui, Page::Save);
    }

    fn choose_cut(&mut self, ui: &mut Ui) -> Option<Cut> {
        if self.project.cuts.is_empty() {
            card(ui, "", |ui| {
                ui.label("There is no smaller version yet.");
                if primary(ui, true, "Make one").clicked() {
                    self.page = Page::Shrink;
                }
            });
            return None;
        }
        if self.project.cuts.len() > 1 {
            ui.horizontal(|ui| {
                let now = self.project.cut(&self.chosen_cut).map(cut_title).unwrap_or_default();
                egui::ComboBox::from_label("Version").width(260.0).selected_text(now).show_ui(ui, |ui| {
                    for cut in &self.project.cuts {
                        ui.selectable_value(&mut self.chosen_cut, cut.name.clone(), cut_title(cut));
                    }
                });
            });
        }
        let cut = self.project.cut(&self.chosen_cut)?.clone();
        let better = cut.better_than_quick.filter(|b| *b > 0.0).map(|b| format!(" The careful search changed the output {:.0}% less than the quick way.", b * 100.0)).unwrap_or_default();
        status(ui, Mark::Good, format!("{:.0}% of the experts are removed.{better}", cut.removed * 100.0));
        Some(cut)
    }

    /// A still that plays the video in the user's own player when it is clicked.
    fn video(&mut self, ui: &mut Ui, name: &str, id: &str, video: &Path) {
        ui.label(strong(name, 15.0));
        let size = vec2(ui.available_width(), ui.available_width() * 9.0 / 16.0);
        let (rect, response) = ui.allocate_exact_size(size, Sense::click());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::Button, true, format!("Play {id}, {}", name.to_lowercase())));
        if !ui.is_rect_visible(rect) {
            return; // stills are only made for what is on the screen
        }
        let p = palette(ui);
        ui.painter().rect_filled(rect, 10.0, p.field);
        let center = |text: &str| { ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(14.0), p.soft); };
        match self.stills.get(ui.ctx(), video) {
            Still::Ready(picture) => {
                let shape = picture.resolution_vec2();
                let fit = shape * (size.x / shape.x).min(size.y / shape.y);
                egui::Image::new((picture.id(), fit)).corner_radius(10).paint_at(ui, egui::Rect::from_center_size(rect.center(), fit));
                ui.painter().circle_filled(rect.center(), 24.0, Color32::from_black_alpha(170));
                let c = rect.center();
                ui.painter().add(egui::Shape::convex_polygon(vec![c + vec2(-7.0, -10.0), c + vec2(11.0, 0.0), c + vec2(-7.0, 10.0)], Color32::WHITE, Stroke::NONE));
            }
            Still::Loading => center("Loading"),
            Still::Broken => center("This video cannot be read"),
        }
        if response.hovered() || response.has_focus() {
            ui.painter().rect_stroke(rect, 10.0, Stroke::new(3.0, p.accent), egui::StrokeKind::Inside);
        }
        if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
            self.open(video);
        }
    }

    pub(crate) fn open(&mut self, path: &Path) {
        if let Err(e) = open::that_detached(path) {
            self.problem = Some(format!("{} could not be opened: {e}", path.display()));
        }
    }

    // ---- 5. Save ----

    fn save_page(&mut self, ui: &mut Ui) {
        title(ui, "Save the smaller model", "Writes a new model. The one you started from is not changed.");
        let Some(cut) = self.choose_cut(ui) else { return };
        if self.plan.model == ModelId::Lingbot {
            card(ui, "Also compress the rest?", |ui| {
                soft(ui, "Stores the experts that stay with fewer bits. Fewer bits is smaller and a little less exact.");
                for (bits, text) in [(2, "2 bits: smallest, about 8 GB. We looked at 16 videos and liked them"), (3, "3 bits"), (4, "4 bits: closest to the original"), (0, "No, keep them as they are")] {
                    ui.radio_value(&mut self.plan.bits, bits, text);
                }
            });
        }
        card(ui, "Where to?", |ui| {
            let label = ui.label("New folder for the model");
            ui.horizontal(|ui| {
                let width = (ui.available_width() - 110.0).max(120.0);
                ui.add(TextEdit::singleline(&mut self.plan.out).desired_width(width).hint_text("No folder chosen")).labelled_by(label.id);
                if ui.button("Browse…").clicked() {
                    self.pick(ui.ctx(), Pick::Out);
                }
            });
            if self.plan.model == ModelId::Magi2 {
                soft(ui, "For ComfyUI, choose its folder models/diffusion_models.");
            }
            if let Some(free) = Some(self.plan.out.trim()).filter(|o| !o.is_empty()).and_then(|o| free_space(Path::new(o))) {
                soft(ui, format!("{} free there.", gigabytes(free)));
            }
        });
        let ready = !self.plan.out.trim().is_empty() && !self.busy() && self.found().is_some_and(|f| f.installed(self.plan.model));
        if primary(ui, ready, "Save the model").clicked() {
            self.saved = None;
            let steps = python::save(&self.python(), &self.plan, &self.project, &cut.name);
            self.start(ui.ctx(), Kind::Save, steps);
        }
        if let Some((before, after)) = self.saved {
            ui.add_space(8.0);
            card(ui, "Your model is ready", |ui| {
                let accent = palette(ui).accent;
                ui.label(strong(format!("{before:.1} GB → {after:.1} GB"), 30.0).color(accent));
                ui.label(format!("{:.0}% smaller", (1.0 - after / before.max(1e-9)) * 100.0));
                if ui.button("Open the folder").clicked() {
                    self.open(&std::path::PathBuf::from(self.plan.out.trim()));
                }
            });
        }
    }
}

fn cut_title(cut: &Cut) -> String {
    format!("{}, {:.0}% removed", if cut.name.starts_with("search") { "Careful" } else if cut.name.starts_with("quick") { "Quick" } else { &cut.name }, cut.removed * 100.0)
}

/// Large buttons side by side, as tall as the longest text needs. Returns the one that was clicked.
fn choices(ui: &mut Ui, all: &[(bool, &str, &str)]) -> Option<usize> {
    let width = (ui.available_width() - ui.spacing().item_spacing.x * (all.len() - 1) as f32) / all.len() as f32 - 60.0;
    let font = egui::TextStyle::Body.resolve(ui.style());
    let tallest = all.iter().map(|(_, _, about)| ui.painter().layout((*about).to_owned(), font.clone(), Color32::WHITE, width).size().y).fold(0.0, f32::max);
    let mut clicked = None;
    ui.columns(all.len(), |columns| {
        for (i, (ui, (on, name, about))) in columns.iter_mut().zip(all).enumerate() {
            if choice(ui, *on, name, about, tallest + 62.0) {
                clicked = Some(i);
            }
        }
    });
    clicked
}

/// A large button to choose one of a few. Says which one is chosen by a sign, a border and to screen readers.
fn choice(ui: &mut Ui, on: bool, name: &str, about: &str, height: f32) -> bool {
    let p = palette(ui);
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::accesskit::Role::RadioButton, ui.is_enabled(), on, format!("{name}. {about}")));
    let lit = response.hovered() || response.has_focus();
    let edge = if on || lit { Stroke::new(2.0, p.accent) } else { Stroke::new(1.0, p.line) };
    ui.painter().rect(rect, 14.0, if on { p.tint } else { p.card }, edge, egui::StrokeKind::Inside);
    let dot = rect.left_top() + vec2(26.0, 28.0);
    ui.painter().circle_stroke(dot, 8.0, Stroke::new(2.0, if on { p.accent } else { p.line }));
    if on {
        ui.painter().circle_filled(dot, 4.5, p.accent);
    }
    ui.scope_builder(egui::UiBuilder::new().max_rect(egui::Rect::from_min_max(rect.left_top() + vec2(46.0, 16.0), rect.right_bottom() - vec2(14.0, 8.0))).layout(egui::Layout::top_down(egui::Align::Min)), |ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.add(egui::Label::new(strong(name, 18.0)).selectable(false));
        ui.add(egui::Label::new(RichText::new(about).color(if on { p.text } else { p.soft })).selectable(false).wrap());
    });
    response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

fn risk_row(ui: &mut Ui, kind: &str, worst: Option<f32>) {
    let p = palette(ui);
    ui.horizontal(|ui| {
        ui.spacing_mut().interact_size.y = 24.0;
        ui.allocate_ui_with_layout(vec2(130.0, 24.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_min_width(130.0);
            ui.add(egui::Label::new(prompts::title(kind)).truncate());
        });
        let width = (ui.available_width() - 170.0).max(60.0);
        let (rect, _) = ui.allocate_exact_size(vec2(width, 10.0), Sense::hover());
        ui.painter().rect_filled(rect, 5.0, p.line.gamma_multiply(0.3));
        if let Some(worst) = worst {
            let high = worst > HIGH_RISK;
            let mut bar = rect;
            bar.set_width(rect.width() * (worst / 30.0).clamp(0.01, 1.0));
            ui.painter().rect_filled(bar, 5.0, if high { p.warn } else { p.accent });
            ui.label(format!("{worst:.1}%{}", if high { "  Look closely" } else { "" }));
        } else {
            soft(ui, "Not tested");
        }
    });
}
