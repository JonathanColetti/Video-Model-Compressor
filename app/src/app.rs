//! The state of the window, the menu at the side and the bar that follows a job.
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use eframe::egui::{self, Align, Layout, Margin, RichText, ScrollArea, Stroke, Ui};

use crate::compare::Stills;
use crate::job::{Job, Kind, Outcome, Step};
use crate::prompts;
use crate::python::{self, Found};
use crate::store::{Look, ModelId, Plan, Project, Settings, find_comfy, read_json, write_json};
use crate::theme::{self, Mark, PAGE_WIDTH, palette, primary, soft, status, strong};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Model,
    Protect,
    Shrink,
    Compare,
    Save,
}

impl Page {
    pub const ALL: [Self; 5] = [Self::Model, Self::Protect, Self::Shrink, Self::Compare, Self::Save];

    pub fn name(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Protect => "What to protect",
            Self::Shrink => "Make it smaller",
            Self::Compare => "Compare",
            Self::Save => "Save",
        }
    }
}

pub enum Check {
    Waiting(Receiver<Result<Found, String>>),
    Done(Found),
    Failed(String),
}

/// What a folder window was opened for
#[derive(Clone, PartialEq)]
pub enum Pick {
    Project,
    Setting(&'static str),
    Out,
}

pub struct Studio {
    pub settings: Settings,
    saved_settings: Settings,
    pub plan: Plan,
    saved_plan: Plan,
    pub project: Project,
    pub page: Page,
    pub check: Check,
    pub job: Option<Job>,
    pub stills: Stills,
    pub chosen_cut: String,
    pub saved: Option<(f64, f64)>,
    pub problem: Option<String>,
    picking: Option<(Pick, Receiver<Option<PathBuf>>)>,
    show_log: bool,
    ask_close: bool,
    config: PathBuf,
}

pub fn config_file() -> PathBuf {
    dirs::config_dir().unwrap_or_else(|| ".".into()).join("vmc-studio").join("settings.json")
}

fn first_project() -> PathBuf {
    dirs::document_dir().or_else(dirs::home_dir).unwrap_or_else(|| ".".into()).join("Video models").join("my first model")
}

impl Studio {
    pub fn new(ctx: &egui::Context, config: PathBuf) -> Self {
        theme::install(ctx);
        let settings: Settings = read_json(&config).unwrap_or_default();
        let folder = settings.last_project.clone().unwrap_or_else(first_project);
        let mut app = Self { check: start_check(ctx, &settings), saved_settings: settings.clone(), settings, plan: Plan::default(), saved_plan: Plan::default(), project: Project::default(), page: Page::Model,
                             job: None, stills: Stills::new(ctx.clone()), chosen_cut: String::new(), saved: None, problem: None, picking: None, show_log: false, ask_close: false, config };
        app.set_look(ctx);
        app.open_project(&folder);
        app
    }

    pub fn set_look(&self, ctx: &egui::Context) {
        ctx.set_theme(match self.settings.look {
            Look::System => egui::ThemePreference::System,
            Look::Light => egui::ThemePreference::Light,
            Look::Dark => egui::ThemePreference::Dark,
        });
    }

    pub fn open_project(&mut self, folder: &Path) {
        self.project = Project::read(folder);
        self.plan = read_json(&folder.join("studio.json")).unwrap_or_default();
        if let Some(model) = self.project.model {
            self.plan.model = model;
        }
        self.saved_plan = self.plan.clone();
        self.settings.last_project = Some(folder.to_owned());
        self.stills.clear();
        self.saved = None;
        self.chosen_cut = self.project.cuts.last().map(|c| c.name.clone()).unwrap_or_default();
    }

    pub fn refresh(&mut self) {
        self.project = Project::read(&self.project.folder);
        if self.project.cut(&self.chosen_cut).is_none() {
            self.chosen_cut = self.project.cuts.last().map(|c| c.name.clone()).unwrap_or_default();
        }
    }

    pub fn check_again(&mut self, ctx: &egui::Context) {
        self.check = start_check(ctx, &self.settings);
    }

    pub fn python(&self) -> PathBuf {
        python::choose(&self.settings)
    }

    pub fn found(&self) -> Option<&Found> {
        if let Check::Done(found) = &self.check { Some(found) } else { None }
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(Job::running)
    }

    pub fn start(&mut self, ctx: &egui::Context, kind: Kind, steps: Vec<Step>) {
        if self.busy() {
            return;
        }
        self.problem = None;
        let ctx = ctx.clone();
        self.job = Some(Job::start(kind, steps, move || ctx.request_repaint()));
    }

    /// Writes the prompts for the tool and starts. The tool refuses other prompts in a project that has begun.
    pub fn start_shrink(&mut self, ctx: &egui::Context) {
        if !self.project.started {
            let file = prompts::File { prompts: prompts::build(&self.plan) };
            if let Err(e) = write_json(&self.project.folder.join("prompts.json"), &file) {
                self.problem = Some(format!("The project folder cannot be written: {e}"));
                return;
            }
        }
        let steps = python::shrink(&self.python(), &self.plan, &self.settings, &self.project);
        self.start(ctx, Kind::Shrink, steps);
    }

    /// What is still missing before the main button works, in words.
    pub fn missing(&self) -> Vec<String> {
        let mut out = vec![];
        match &self.check {
            Check::Done(found) if found.ready(self.plan.model) => {}
            Check::Waiting(_) => out.push("Your computer is still being checked.".into()),
            _ => out.push("The tool is not ready on this computer. See the page Model.".into()),
        }
        if !self.settings.has_all(self.plan.model) {
            out.push(match self.settings.home(self.plan.model) {
                None => format!("Choose the {}. See the page Model.", self.plan.model.home().1),
                Some(_) => format!("{} is not complete yet. See the page Model.", self.plan.model.title()),
            });
        }
        if !self.project.started {
            let prompts = prompts::build(&self.plan);
            if !prompts.iter().any(|p| p.usage == "choose") {
                out.push("Choose at least one kind of video to protect.".into());
            } else if !prompts.iter().any(|p| p.usage == "test") {
                out.push("Write at least 3 prompts of your own, or add a kind from the list. One of them is kept for testing.".into());
            }
        }
        out
    }

    /// Fills in the ComfyUI folder, if the user has not chosen one and it is in a usual place.
    pub fn look_for_comfy(&mut self) {
        let key = ModelId::Magi2.home().0;
        if self.settings.home(ModelId::Magi2).is_none()
            && let Some(found) = find_comfy([dirs::home_dir(), dirs::document_dir(), dirs::desktop_dir(), dirs::download_dir()].into_iter().flatten())
        {
            self.settings.folders.insert(key.into(), found.to_string_lossy().into_owned());
        }
    }

    pub fn pick(&mut self, ctx: &egui::Context, what: Pick) {
        if self.picking.is_some() {
            return;
        }
        let (send, receive) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = send.send(rfd::FileDialog::new().pick_folder());
            ctx.request_repaint();
        });
        self.picking = Some((what, receive));
    }

    fn take_picked(&mut self) {
        let Some((what, receive)) = &self.picking else { return };
        let Ok(answer) = receive.try_recv() else { return };
        let what = what.clone();
        self.picking = None;
        let Some(folder) = answer else { return };
        match what {
            Pick::Project => self.open_project(&folder),
            Pick::Setting(key) => {
                self.settings.folders.insert(key.into(), folder.to_string_lossy().into_owned());
            }
            Pick::Out => self.plan.out = folder.join(self.out_name()).to_string_lossy().into_owned(),
        }
    }

    pub fn out_name(&self) -> String {
        format!("{}_{}", self.plan.model.id(), self.chosen_cut)
    }

    fn follow_job(&mut self, ctx: &egui::Context) {
        let Some(job) = &mut self.job else { return };
        if !job.update() {
            return;
        }
        let (kind, good) = (job.kind, job.outcome == Some(Outcome::Done));
        let sizes = job.log.iter().rev().find_map(|l| python::sizes(l));
        self.refresh();
        match kind {
            Kind::Install => self.check_again(ctx),
            Kind::Shrink if good => {
                self.chosen_cut = self.plan.cut_name();
                self.page = Page::Compare;
            }
            Kind::Preview => self.stills.clear(),
            Kind::Save if good => self.saved = sizes,
            _ => {}
        }
    }

    fn keep_changes(&mut self) {
        if self.settings != self.saved_settings {
            if let Err(e) = write_json(&self.config, &self.settings) {
                self.problem = Some(format!("The settings could not be saved: {e}"));
            }
            self.saved_settings = self.settings.clone();
        }
        if self.plan != self.saved_plan {
            if let Err(e) = write_json(&self.project.folder.join("studio.json"), &self.plan) {
                self.problem = Some(format!("The project folder cannot be written: {e}"));
            }
            self.saved_plan = self.plan.clone();
        }
    }

    /// Is this step finished? Only if the steps before it are, so that the ticks follow the order of the work.
    fn done(&self, page: Page) -> bool {
        Page::ALL.into_iter().take_while(|p| *p != page).chain([page]).all(|p| self.has_result(p))
    }

    fn has_result(&self, page: Page) -> bool {
        match page {
            Page::Model => self.found().is_some_and(|f| f.ready(self.plan.model)) && self.settings.has_all(self.plan.model),
            Page::Protect => self.project.started,
            Page::Shrink => !self.project.cuts.is_empty(),
            Page::Compare => self.project.cuts.iter().any(|c| !c.pairs.is_empty()),
            Page::Save => self.saved.is_some(),
        }
    }

    fn menu(&mut self, ui: &mut Ui) {
        let p = palette(ui);
        ui.add_space(6.0);
        ui.label(strong("Video Model\nCompressor", 20.0));
        ui.add_space(14.0);
        for (i, page) in Page::ALL.into_iter().enumerate() {
            let (here, done) = (self.page == page, self.done(page));
            let number = if done { String::new() } else { (i + 1).to_string() };
            let ink = if here { p.text } else { p.soft };
            let name = if here { strong(page.name(), 15.5).color(ink) } else { RichText::new(page.name()).color(ink) };
            let button = egui::Button::new((egui::Atom::from(RichText::new("    ")), name)).right_text("")
                .fill(if here { p.tint } else { egui::Color32::TRANSPARENT }).stroke(Stroke::NONE).min_size(egui::vec2(ui.available_width(), 42.0));
            let click = ui.add(button);
            click.widget_info(|| egui::WidgetInfo::selected(egui::accesskit::Role::Tab, true, here, format!("Step {}: {}{}", i + 1, page.name(), if done { ", finished" } else { "" })));
            if done {
                theme::sign(ui.painter(), click.rect.left_center() + egui::vec2(20.0, 0.0), Mark::Good, p);
            } else {
                ui.painter().text(click.rect.left_center() + egui::vec2(20.0, 0.0), egui::Align2::CENTER_CENTER, number, egui::FontId::new(14.0, theme::bold()), if here { p.accent } else { p.soft });
            }
            if click.clicked() {
                self.page = page;
            }
        }
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let zoom = ui.ctx().zoom_factor();
                for (text, name, to) in [("A−", "Smaller text", zoom - 0.1), ("A+", "Larger text", zoom + 0.1)] {
                    let button = ui.add_enabled((0.7..=2.05).contains(&to), egui::Button::new(text)).on_hover_text(name);
                    button.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::Button, true, name));
                    if button.clicked() {
                        ui.ctx().set_zoom_factor(to);
                    }
                }
            });
            let before = self.settings.look;
            egui::ComboBox::from_label("Look").width(96.0).selected_text(format!("{before:?}")).show_ui(ui, |ui| {
                for look in [Look::System, Look::Light, Look::Dark] {
                    ui.selectable_value(&mut self.settings.look, look, format!("{look:?}"));
                }
            });
            if before != self.settings.look {
                self.set_look(ui.ctx());
            }
        });
    }

    fn job_bar(&mut self, ui: &mut Ui) {
        let Some(job) = &self.job else { return };
        let (mut close, mut stop) = (false, false);
        ui.horizontal(|ui| {
            match &job.outcome {
                None => {
                    ui.add(egui::Spinner::new().size(18.0));
                    let count = if job.steps > 1 { format!("Step {} of {}: ", job.step.max(1), job.steps) } else { String::new() };
                    ui.label(strong(format!("{count}{}", job.title), 15.5));
                }
                Some(Outcome::Done) => status(ui, Mark::Good, format!("Finished: {}", job.title)),
                Some(Outcome::Stopped) => status(ui, Mark::Warn, "Stopped. Start again to go on where it was."),
                Some(Outcome::Failed(_)) => status(ui, Mark::Bad, format!("This did not work: {}", job.title)),
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if job.running() {
                    stop = ui.add_enabled(!job.stopping(), egui::Button::new(if job.stopping() { "Stopping…" } else { "Stop" })).clicked();
                } else {
                    close = ui.button("Close").clicked();
                }
                if ui.button(if self.show_log { "Hide details" } else { "Details" }).clicked() {
                    self.show_log = !self.show_log;
                }
            });
        });
        if let Some(Outcome::Failed(why)) = &job.outcome {
            soft(ui, why.as_str());
        }
        if job.running() {
            if let Some(progress) = job.progress {
                let left = job.time_left().map(|t| format!(", about {} left", words(t))).unwrap_or_default();
                let text = format!("{} of {}{left}", progress.done, progress.total);
                let fill = palette(ui).accent;
                ui.add(egui::ProgressBar::new(progress.fraction()).desired_height(10.0).fill(fill));
                soft(ui, text);
                ui.ctx().request_repaint_after(Duration::from_secs(5)); // the time left goes down by itself
            } else {
                soft(ui, job.log.back().map_or("Starting", String::as_str).chars().take(140).collect::<String>());
            }
        }
        if self.show_log {
            ScrollArea::both().max_height(200.0).auto_shrink([false, true]).stick_to_bottom(true).id_salt("log").show_rows(ui, 16.0, job.log.len(), |ui, rows| {
                for line in job.log.range(rows) {
                    ui.add(egui::Label::new(RichText::new(line).monospace()).extend());
                }
            });
            if ui.button("Copy details").clicked() {
                ui.ctx().copy_text(job.log.iter().map(String::as_str).collect::<Vec<_>>().join("\n"));
            }
        }
        if stop {
            job.stop();
        }
        if close {
            self.job = None;
        }
    }

    fn closing(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) && self.busy() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.ask_close = true;
        }
        if !self.ask_close {
            return;
        }
        let answer = egui::Modal::new(egui::Id::unique("close")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.label(strong("Stop the work and close?", 20.0));
            ui.label("Finished videos are kept. Next time it goes on where it was.");
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let stay = primary(ui, true, "Keep working").clicked();
                (stay, ui.add_sized([150.0, 44.0], egui::Button::new("Stop and close")).clicked())
            }).inner
        });
        if answer.inner.1 {
            self.job = None; // dropping it stops it
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if answer.inner.0 || answer.inner.1 || answer.should_close() {
            self.ask_close = false;
        }
    }
}

fn start_check(ctx: &egui::Context, settings: &Settings) -> Check {
    let (send, receive) = channel();
    let (ctx, python) = (ctx.clone(), python::choose(settings));
    std::thread::spawn(move || {
        let _ = send.send(python::check(&python));
        ctx.request_repaint();
    });
    Check::Waiting(receive)
}

/// "2 hours 10 minutes"
pub fn words(t: Duration) -> String {
    let minutes = t.as_secs().div_ceil(60);
    let count = |n: u64, unit: &str| format!("{n} {unit}{}", if n == 1 { "" } else { "s" });
    match (minutes / 60, minutes % 60) {
        (0, 0 | 1) => "1 minute".into(),
        (0, m) => count(m, "minute"),
        (h, 0) => count(h, "hour"),
        (h, m) => format!("{} {}", count(h, "hour"), count(m, "minute")),
    }
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let Check::Waiting(answer) = &self.check && let Ok(answer) = answer.try_recv() {
            self.check = answer.map_or_else(Check::Failed, Check::Done);
        }
        self.take_picked();
        self.follow_job(&ctx);
        let p = palette(ui);
        egui::Panel::left("menu").exact_size(216.0).resizable(false).show_separator_line(false).frame(egui::Frame::new().fill(p.side).inner_margin(Margin::symmetric(14, 18))).show(ui, |ui| self.menu(ui));
        if self.job.is_some() {
            egui::Panel::bottom("job").resizable(false).show_separator_line(false).frame(egui::Frame::new().fill(p.card).inner_margin(Margin::symmetric(24, 14))).show(ui, |ui| self.job_bar(ui));
        }
        egui::CentralPanel::default().frame(egui::Frame::new().fill(p.back).inner_margin(Margin::symmetric(24, 14))).show(ui, |ui| {
            ScrollArea::vertical().id_salt(self.page.name()).auto_shrink(false).show(ui, |ui| {
                let side = ((ui.available_width() - PAGE_WIDTH) / 2.0).max(0.0);
                egui::Frame::new().inner_margin(Margin { left: side as i8, right: side as i8, top: 0, bottom: 20 }).show(ui, |ui| {
                    ui.set_width(ui.available_width().min(PAGE_WIDTH));
                    if let Some(problem) = self.problem.clone() {
                        status(ui, Mark::Bad, problem);
                    }
                    self.show_page(ui);
                });
            });
        });
        self.closing(&ctx);
        if !ctx.input(|i| i.pointer.any_down()) {
            self.keep_changes(); // not while a slider is being moved
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_in_words() {
        let t = |s| words(Duration::from_secs(s));
        assert_eq!([t(0), t(61), t(3600), t(7860)], ["1 minute", "2 minutes", "1 hour", "2 hours 11 minutes"]);
    }
}
