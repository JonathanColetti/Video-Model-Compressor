//! Uses the window like a person does. The library also checks here that every button and field has a name for screen readers.
use std::fs;
use std::path::{Path, PathBuf};

use eframe::egui::{Theme, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use vmc_studio::app::{Check, Page, Studio};
use vmc_studio::job::{Job, Kind, Step};
use vmc_studio::python::Found;

fn window(dir: &Path, size: (f32, f32), theme: Theme) -> Harness<'static, Studio> {
    let project = dir.join("project");
    fs::write(dir.join("settings.json"), serde_json::json!({"look": if theme == Theme::Dark { "Dark" } else { "Light" }, "last_project": project, "python": "/no/python"}).to_string()).unwrap();
    let config = dir.join("settings.json");
    let mut h = Harness::builder().with_size(vec2(size.0, size.1)).with_theme(theme).with_max_steps(40).build_eframe(move |cc| Studio::new(&cc.egui_ctx, config));
    h.state_mut().check = Check::Done(Found { python: "3.12.3".into(), torch: Some("2.11".into()), tool: true, search: true, lingbot: true, cards: vec![("NVIDIA GeForce RTX 5060 Ti".into(), 17_100_000_000)], ffmpeg: true });
    h.run_ok();
    h
}

fn write(path: PathBuf, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// A project as the Python tool leaves it behind
fn finished(dir: &Path) {
    let p = dir.join("project");
    write(p.join("run.json"), r#"{"model":"magi2","prompts":[{"name":"a","type":"animal","use":"choose","text":"A fox"},{"name":"b","type":"animal","use":"test","text":"A golden retriever sprints along a beach"},{"name":"c","type":"speech","use":"test","text":"A man says something"}]}"#);
    for n in ["a", "b", "c"] {
        write(p.join(format!("full/{n}.json")), "{}");
    }
    write(p.join("cuts/search25.pt"), "");
    write(p.join("cuts/search25.json"), r#"{"removed":0.25,"search":{"score":0.053},"plain_cut_score":0.0736}"#);
    write(p.join("cuts/search25_map.md"), "| Type of video | Tested | video | audio |\n| --- | --- | --- | --- |\n| speech | 1 | 17.8% | 9.0% |\n| animal | 1 | 6.1% | 5.0% |\n| food | 0 | not tested | not tested |\n");
    write(p.join("previews/search25/b.json"), "{}");
}

#[test]
fn a_new_user_is_told_what_is_missing() {
    let dir = tempfile::tempdir().unwrap();
    let mut h = window(dir.path(), (1120.0, 1600.0), Theme::Dark);
    h.get_by_label("Next: What to protect").click();
    h.run_ok();
    assert_eq!(h.state().page, Page::Protect);
    h.get_by_label("Animals").click();
    h.run_ok();
    assert!(!h.state().plan.protect.contains("animal"));
    h.get_by_label("Next: Make it smaller").click();
    h.run_ok();
    assert!(h.query_by_label_contains("Choose the ComfyUI folder").is_some());
    h.get_by_label("Start").click(); // switched off: nothing may happen
    h.run_ok();
    assert!(h.state().job.is_none());
    // the choice is still there after the app starts again
    drop(h);
    assert!(!window(dir.path(), (1120.0, 800.0), Theme::Dark).state().plan.protect.contains("animal"));
}

#[test]
fn works_with_the_keyboard_alone() {
    use eframe::egui::Key;
    let dir = tempfile::tempdir().unwrap();
    let mut h = window(dir.path(), (1120.0, 800.0), Theme::Dark);
    h.get_by_label("Step 3: Make it smaller").focus();
    h.run_ok();
    h.key_press(Key::Enter);
    h.run_ok();
    assert_eq!(h.state().page, Page::Shrink);
    h.get_by_label_contains("Careful.").focus();
    h.run_ok();
    h.key_press(Key::Space);
    h.run_ok();
    assert!(h.state().plan.careful);
}

#[test]
fn a_finished_project_shows_its_result() {
    let dir = tempfile::tempdir().unwrap();
    finished(dir.path());
    let mut h = window(dir.path(), (1120.0, 1200.0), Theme::Dark);
    for step in ["Step 1: Model", "Step 2: What to protect", "Step 3: Make it smaller", "Step 4: Compare"] {
        assert!(h.query_by_label(step).is_some(), "{step} has no tick while the model is not there");
    }
    for needed in ["custom_nodes/MAGI-2-ComfyUI/requirements.txt", "models/diffusion_models/qtip_15_mix_sharded/model.safetensors.index.json", "models/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"] {
        write(dir.path().join(needed), "");
    }
    h.state_mut().settings.folders.insert("comfy_dir".into(), dir.path().to_string_lossy().into_owned());
    h.run_ok();
    assert!(h.query_by_label("Step 5: Save").is_some());
    h.get_by_label("Step 4: Compare, finished").click();
    h.run_ok();
    assert!(h.query_by_label_contains("28% less than the quick way").is_some());
    assert!(h.query_by_label_contains("17.8%  Look closely").is_some());
    assert!(h.query_by_label("Make the others").is_some());
}

/// From the first click to the saved model, with the real Python tool and a pretend model:
/// VMC_TEST_PYTHON=python with torch, VMC_TEST_PATH=what has to be on PYTHONPATH
#[cfg(unix)]
#[test]
fn from_start_to_saved_with_the_real_tool() {
    use std::os::unix::fs::PermissionsExt;
    let Ok(python) = std::env::var("VMC_TEST_PYTHON") else { return };
    let dir = tempfile::tempdir().unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    write(dir.path().join("run.py"), r#"
import sys
from pathlib import Path
from toy import Toy
from vmcompressor import cli, models
class Pretend(Toy):
    options = {**Toy.options, "nodes_dir": None, "models_dir": None, "card_gb": 8.0}
    @classmethod
    def export(cls, options, keep, out, note, bits=0):
        out.mkdir(parents=True); (out / "model").write_bytes(b"x")
        return 113_100_000_000, 87_300_000_000
models.get = lambda name: Pretend
import vmcompressor.project as p; p.models.get = models.get
sys.exit(cli.main(sys.argv[3:]))
"#);
    let shim = dir.path().join("python");
    write(shim.clone(), &format!("#!/bin/sh\nexport PYTHONPATH='{0}:{0}/tests:{1}' PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=\nexec '{python}' '{2}/run.py' \"$@\"\n",
        repo.display(), std::env::var("VMC_TEST_PATH").unwrap_or_default(), dir.path().display()));
    fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();
    for needed in ["custom_nodes/MAGI-2-ComfyUI/requirements.txt", "models/diffusion_models/qtip_15_mix_sharded/model.safetensors.index.json", "models/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"] {
        write(dir.path().join(needed), "");
    }
    let mut h = window(dir.path(), (1120.0, 1600.0), Theme::Dark);
    let s = h.state_mut();
    s.settings.python = shim.to_string_lossy().into_owned();
    s.settings.folders.insert("comfy_dir".into(), dir.path().to_string_lossy().into_owned());
    s.plan.protect = ["cars".to_owned(), "speech".to_owned()].into();
    s.plan.own_prompts = "A chef cooks\nA cook bakes\nA \"quoted\" chef's cake".into();
    (s.plan.careful, s.plan.trials) = (true, 12);
    s.page = Page::Shrink;
    h.run_ok();
    let finish = |h: &mut Harness<'static, Studio>| {
        let start = std::time::Instant::now();
        while h.state().busy() {
            assert!(start.elapsed().as_secs() < 100, "too slow");
            std::thread::sleep(std::time::Duration::from_millis(30));
            h.step();
        }
        h.run_ok();
        let job = h.state().job.as_ref().unwrap();
        assert_eq!(job.outcome, Some(vmc_studio::job::Outcome::Done), "{:?}", job.log);
    };
    h.get_by_label("Start").click();
    h.run_ok();
    finish(&mut h);
    assert_eq!(h.state().page, Page::Compare);
    let cut = h.state().project.cut("search25").unwrap().clone();
    assert!(cut.better_than_quick.is_some() && cut.risks.iter().any(|r| r.kind == "my videos" && r.tested == 1), "{cut:?}");
    h.get_by_label("Make the test videos").click();
    h.run_ok();
    finish(&mut h);
    assert_eq!(h.state().project.cut("search25").unwrap().pairs.len(), h.state().project.tests);
    h.state_mut().page = Page::Save;
    h.state_mut().plan.out = dir.path().join("new model").to_string_lossy().into_owned();
    h.run_ok();
    h.get_by_label("Save the model").click();
    h.run_ok();
    finish(&mut h);
    assert_eq!(h.state().saved, Some((113.1, 87.3)));
    assert!(h.query_by_label("23% smaller").is_some());
}

/// The smallest window, and text at 200%: nothing may be cut off at the side
#[test]
fn fits_in_a_small_window() {
    let dir = tempfile::tempdir().unwrap();
    finished(dir.path());
    for (size, zoom) in [((720.0, 520.0), 1.0), ((1440.0, 1000.0), 2.0)] {
        for page in Page::ALL {
            let mut h = window(dir.path(), size, Theme::Light);
            h.ctx.set_zoom_factor(zoom);
            h.state_mut().page = page;
            h.run_ok();
            h.run_ok();
            for node in h.query_all_by_role(eframe::egui::accesskit::Role::Button) {
                let r = node.rect();
                assert!(r.right() <= size.0 / zoom + 1.0, "{page:?} at {zoom}: a button ends at {}", r.right());
            }
            if let Ok(out) = std::env::var("VMC_PICTURES") {
                h.render().unwrap().save(Path::new(&out).join(format!("small{zoom}_{page:?}.png"))).unwrap();
            }
        }
    }
}

/// Draws every page, to look at: VMC_PICTURES=folder cargo test pictures
#[test]
fn pictures() {
    let Ok(out) = std::env::var("VMC_PICTURES") else { return };
    let dir = tempfile::tempdir().unwrap();
    finished(dir.path());
    if let Ok(video) = std::env::var("VMC_VIDEO") {
        for to in ["full/b.mp4", "previews/search25/b.mp4"] {
            fs::copy(&video, dir.path().join("project").join(to)).unwrap();
        }
    }
    let new = tempfile::tempdir().unwrap();
    for (theme, look) in [(Theme::Dark, "dark"), (Theme::Light, "light")] {
        for (i, page) in Page::ALL.into_iter().enumerate() {
            let mut h = window(if i < 3 { new.path() } else { dir.path() }, (1120.0, match page { Page::Model => 1330.0, Page::Compare => 1150.0, _ => 800.0 }), theme);
            h.state_mut().page = page;
            if page == Page::Model {
                write(new.path().join("custom_nodes/MAGI-2-ComfyUI/requirements.txt"), "");
                h.state_mut().settings.folders.insert("comfy_dir".into(), new.path().to_string_lossy().into_owned());
            }
            if page == Page::Save {
                h.state_mut().saved = Some((113.1, 87.3));
                h.state_mut().plan.out = "/home/me/ComfyUI/models/diffusion_models/magi2_search25".into();
            }
            if page == Page::Compare && cfg!(unix) {
                let ctx = h.ctx.clone();
                h.state_mut().job = Some(Job::start(Kind::Preview, vec![Step::new("Making the test videos with the smaller model", "sh", ["-c", "echo '30 videos to make'; sleep 0.3; echo '[7/30] animal_005'; sleep 30"])], move || ctx.request_repaint()));
                for _ in 0..60 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    h.step();
                }
            }
            h.run_ok();
            h.render().unwrap().save(Path::new(&out).join(format!("{look}_{}.png", i + 1))).unwrap();
        }
    }
}
