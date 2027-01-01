//! Finds and checks the Python that runs the compression tool, and writes the commands for every button.
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::job::{Step, quiet};
use crate::store::{ModelId, Plan, Project, Settings};

const TOOL: &str = "https://github.com/JonathanColetti/Video-Model-Compressor/archive/refs/heads/main.zip";
const TORCH_WINDOWS: &str = "https://download.pytorch.org/whl/cu128"; // on Windows the usual source has no graphics card support
const LINGBOT_NEEDS: [&str; 6] = ["accelerate>=1.8", "diffusers>=0.39", "transformers>=5.0,<6", "huggingface_hub", "scipy", "torchvision"];
const GET_SUPPORT: &str = include_str!("../../scripts/download_turbo.py"); // text encoder, decoders and turbo LoRA

const CHECK: &str = r#"
import importlib.util as u, json, platform
has = lambda n: u.find_spec(n) is not None
out = {"python": platform.python_version(), "tool": has("vmcompressor"), "search": has("optuna") and has("cmaes"), "lingbot": all(map(has, ("accelerate", "diffusers", "transformers", "torchvision"))), "torch": None, "cards": []}
if has("torch"):
    import torch
    out["torch"] = torch.__version__
    if torch.cuda.is_available():
        out["cards"] = [[torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory] for i in range(torch.cuda.device_count())]
print("CHECK" + json.dumps(out))
"#;

const GET_LINGBOT: &str = r#"
import io, shutil, sys, urllib.request, zipfile
from pathlib import Path
from huggingface_hub import snapshot_download
model, code = Path(sys.argv[1]), Path(sys.argv[2])
snapshot_download("robbyant/lingbot-video-moe-dmd-30b-a3b", revision="3541a488761a6ce7a19456c3cbf881319565dea6", local_dir=model)
if not (code / "lingbot_video" / "__init__.py").is_file():
    print("Getting the code", flush=True)
    with urllib.request.urlopen("https://github.com/Robbyant/lingbot-video/archive/dd5c231e793406c6a8893e9e4307008a9c2adfe4.zip", timeout=120) as r:
        files = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in files.namelist():
        inside = name.split("/", 1)[1]
        if not name.endswith("/") and (inside.startswith("lingbot_video/") or inside == "LICENSE"):
            (code / inside).parent.mkdir(parents=True, exist_ok=True)
            (code / inside).write_bytes(files.read(name))
print("READY", flush=True)
"#;

// The same version as in setup_magi2_lite.py: a test compares them.
const GET_MAGI2_NODES: &str = r#"
import io, sys, urllib.request, zipfile
from pathlib import Path
VERSION = "69c2208a916ececb80ab085f5530f645c10044ae"
nodes = Path(sys.argv[1])
if not (nodes / "requirements.txt").is_file():
    nodes.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://github.com/alisson-anjos/MAGI-2-ComfyUI/archive/{VERSION}.zip", timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(nodes.parent)
    (nodes.parent / f"MAGI-2-ComfyUI-{VERSION}").rename(nodes)
print("READY", flush=True)
"#;

const GET_MAGI2: &str = r#"
import sys
from huggingface_hub import snapshot_download
snapshot_download("Alissonerdx/MAGI-2-ComfyUI", revision="8a499cda63c003a782c48287292cad1f065aaeda", allow_patterns=["qtip_15_mix_sharded/*"], local_dir=sys.argv[1] + "/diffusion_models")
print("READY", flush=True)
"#;

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct Found {
    pub python: String,
    pub torch: Option<String>,
    pub tool: bool,
    pub search: bool,
    pub lingbot: bool,
    pub cards: Vec<(String, u64)>,
    #[serde(default)]
    pub ffmpeg: bool,
}

impl Found {
    pub fn ready(&self, model: ModelId) -> bool {
        self.installed(model) && self.ffmpeg && !self.cards.is_empty()
    }

    pub fn installed(&self, model: ModelId) -> bool {
        self.tool && self.torch.is_some() && self.search && (model != ModelId::Lingbot || self.lingbot)
    }
}

/// The folder for the app's own Python environment.
pub fn home() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(|| ".".into()).join("vmc-studio").join("python")
}

fn inside(venv: &Path) -> PathBuf {
    if cfg!(windows) { venv.join("Scripts").join("python.exe") } else { venv.join("bin").join("python") }
}

/// The Python to use: the one from the settings, else our own, else the one of the system.
pub fn choose(settings: &Settings) -> PathBuf {
    if !settings.python.trim().is_empty() {
        return settings.python.trim().into();
    }
    let own = inside(&home());
    if own.is_file() { own } else { system().into() }
}

fn system() -> &'static str {
    if cfg!(windows) { "python" } else { "python3" }
}

/// Takes some seconds, because PyTorch is slow to load: call it outside the window's thread.
pub fn check(python: &Path) -> Result<Found, String> {
    let out = quiet(python).args(["-c", CHECK]).output().map_err(|e| format!("Python did not start: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(json) = text.lines().find_map(|l| l.strip_prefix("CHECK")) else {
        let why = String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("no answer").to_owned();
        return Err(format!("Python could not be checked: {why}"));
    };
    let mut found: Found = serde_json::from_str(json).map_err(|e| e.to_string())?;
    found.ffmpeg = ["ffmpeg", "ffprobe"].iter().all(|p| quiet(p).arg("-version").output().is_ok_and(|o| o.status.success()));
    Ok(found)
}

fn pip(python: &Path, title: &str, args: &[&str]) -> Step {
    Step::new(title, python, ["-m", "pip", "install", "--progress-bar", "off"].iter().chain(args).copied())
}

pub fn install(plan: &Plan, settings: &Settings) -> Vec<Step> {
    let (venv, python) = (home(), inside(&home()));
    let pip = |title: &str, args: &[&str]| pip(&python, title, args);
    let mut steps = vec![];
    if !python.is_file() {
        steps.push(Step::new("Making a place for the tool", system(), ["-m", "venv", &venv.to_string_lossy()]));
    }
    steps.push(pip("Installing PyTorch (about 3 GB)", if cfg!(windows) { &["torch", "torchvision", "--index-url", TORCH_WINDOWS] } else { &["torch", "torchvision"] }));
    steps.push(pip("Installing the compression tool", &["--upgrade", &format!("video-model-compressor[search] @ {TOOL}")]));
    match plan.model {
        ModelId::Lingbot => steps.push(pip("Installing what LingBot-Video needs", &LINGBOT_NEEDS)),
        ModelId::Magi2 => {
            let list = settings.folder(ModelId::Magi2, "nodes_dir").unwrap_or_default().join("requirements.txt");
            if list.is_file() {
                steps.push(pip("Installing what MAGI-2 needs", &["-r", &list.to_string_lossy()]));
            }
        }
    }
    steps
}

/// Gets everything that is missing. What is there already is skipped, so this also goes on after a stop.
pub fn download(python: &Path, model: ModelId, settings: &Settings) -> Vec<Step> {
    let folder = |key: &str| text(&settings.folder(model, key).unwrap_or_default());
    match model {
        ModelId::Lingbot => vec![Step::new("Downloading LingBot-Video (70 GB)", python, ["-c", GET_LINGBOT, &folder("model_dir"), &folder("code_dir")])],
        ModelId::Magi2 => {
            let (nodes, models) = (folder("nodes_dir"), folder("models_dir"));
            let list = text(&Path::new(&nodes).join("requirements.txt"));
            vec![Step::new("Getting the program that runs MAGI-2", python, ["-c", GET_MAGI2_NODES, &nodes]),
                 pip(python, "Installing what MAGI-2 needs", &["huggingface_hub", "-r", &list]),
                 Step::new("Downloading the text encoder and decoders (22 GB)", python, ["-c", GET_SUPPORT, &models, "--no-model"]),
                 Step::new("Downloading MAGI-2 (113 GB)", python, ["-c", GET_MAGI2, &models])]
        }
    }
}

fn tool(title: &str, python: &Path, args: impl IntoIterator<Item = String>) -> Step {
    Step::new(title, python, ["-m".to_owned(), "vmcompressor".to_owned()].into_iter().chain(args))
}

fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Record, cut, and write the damage map. What is finished is left out, so this also goes on after a stop.
pub fn shrink(python: &Path, plan: &Plan, settings: &Settings, project: &Project) -> Vec<Step> {
    let (work, name, mut steps) = (text(&project.folder), plan.cut_name(), vec![]);
    let gpus = || ["--gpus".to_owned(), plan.gpus.max(1).to_string()];
    if !project.started || project.recorded < project.videos {
        let mut args = vec!["record".to_owned(), work.clone(), "--model".into(), plan.model.id().into(), "--prompts".into(), text(&project.folder.join("prompts.json"))];
        for key in plan.model.keys() {
            args.extend(["--set".into(), format!("{key}={}", text(&settings.folder(plan.model, key).unwrap_or_default()))]);
        }
        args.extend(["--set".into(), format!("card_gb={}", plan.card_gb)]);
        args.extend(gpus());
        steps.push(tool("Watching which parts your videos use", python, args));
    }
    if project.cut(&name).is_none() {
        let drop = format!("{:.2}", f64::from(plan.drop) / 100.0);
        let named = [work.clone(), "--name".into(), name.clone(), "--drop".into(), drop];
        if plan.careful {
            steps.push(tool("Searching for the parts you will miss least", python,
                            ["search".to_owned()].into_iter().chain(named).chain(["--trials".into(), plan.trials.to_string()]).chain(gpus())));
        } else {
            steps.push(tool("Choosing the parts that work least", python, ["cut".to_owned()].into_iter().chain(named)));
        }
    }
    steps.push(tool("Checking every type of video", python, ["map".to_owned(), work, "--name".into(), name]));
    steps
}

pub fn preview(python: &Path, plan: &Plan, project: &Project, name: &str) -> Vec<Step> {
    vec![tool("Making the test videos with the smaller model", python,
              ["preview".to_owned(), text(&project.folder), "--name".into(), name.into(), "--gpus".into(), plan.gpus.max(1).to_string()])]
}

pub fn save(python: &Path, plan: &Plan, project: &Project, name: &str) -> Vec<Step> {
    let bits = if plan.model == ModelId::Lingbot { plan.bits } else { 0 };
    vec![tool("Writing the smaller model", python,
              ["export".to_owned(), text(&project.folder), "--name".into(), name.into(), "--out".into(), plan.out.trim().into(), "--bits".into(), bits.to_string()])]
}

/// The sizes in the last line of `export`: "out: 113.1 GB -> 87.3 GB"
pub fn sizes(line: &str) -> Option<(f64, f64)> {
    let (before, after) = line.rsplit_once(" -> ")?;
    let number = |t: &str| t.trim().strip_suffix(" GB")?.rsplit(' ').next()?.parse().ok();
    Some((number(before)?, number(after)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn plan() -> (Plan, Settings, Project) {
        let folders = BTreeMap::from([("nodes_dir".to_owned(), "/my nodes".to_owned()), ("models_dir".to_owned(), "/m".to_owned())]);
        (Plan::default(), Settings { folders, ..Settings::default() }, Project { folder: "/work dir".into(), ..Project::default() })
    }

    #[test]
    fn a_new_project_runs_every_step() {
        let (plan, settings, project) = plan();
        let steps = shrink(Path::new("py"), &plan, &settings, &project);
        let commands: Vec<_> = steps.iter().map(|s| s.args[2].as_str()).collect();
        assert_eq!(commands, ["record", "cut", "map"]);
        assert!(steps[0].args.contains(&"nodes_dir=/my nodes".to_owned()), "{:?}", steps[0].args);
        assert!(steps[1].args.ends_with(&["--drop".into(), "0.25".into()]));
    }

    #[test]
    fn finished_steps_are_left_out() {
        let (mut plan, settings, mut project) = plan();
        (project.started, project.videos, project.recorded) = (true, 5, 5);
        plan.careful = true;
        let steps = shrink(Path::new("py"), &plan, &settings, &project);
        assert_eq!(steps.iter().map(|s| s.args[2].as_str()).collect::<Vec<_>>(), ["search", "map"]);
    }

    #[test]
    fn only_lingbot_is_compressed_again() {
        let (mut plan, _, project) = plan();
        plan.out = "/out".into();
        let bits = |p: &Plan| save(Path::new("py"), p, &project, "a")[0].args.last().unwrap().clone();
        assert_eq!(bits(&plan), "0");
        plan.model = ModelId::Lingbot;
        assert_eq!(bits(&plan), "2");
    }

    #[test]
    fn downloads_the_tested_version_into_the_right_folders() {
        let setup = include_str!("../../setup_magi2_lite.py");
        let version = setup.lines().find_map(|l| l.strip_prefix("NODES_VERSION = \"")).unwrap().split('"').next().unwrap();
        assert!(version.len() == 40 && GET_MAGI2_NODES.contains(version));
        let settings = Settings { folders: BTreeMap::from([("comfy_dir".to_owned(), "/Comfy UI".to_owned())]), ..Settings::default() };
        let steps = download(Path::new("py"), ModelId::Magi2, &settings);
        assert_eq!(Path::new(&steps[0].args[2]), Path::new("/Comfy UI/custom_nodes/MAGI-2-ComfyUI"));
        assert!(steps[2..].iter().all(|s| Path::new(&s.args[2]) == Path::new("/Comfy UI/models")));
    }

    #[test]
    fn reads_the_sizes() {
        assert_eq!(sizes("C:\\new model: 113.1 GB -> 87.3 GB"), Some((113.1, 87.3)));
        assert_eq!(sizes("[1/4] a.safetensors"), None);
    }

    #[test]
    fn a_missing_python_is_an_error_and_no_crash() {
        assert!(check(Path::new("/no/python")).is_err());
    }
}
