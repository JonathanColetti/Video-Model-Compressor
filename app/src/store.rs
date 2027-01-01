//! What is on the disk: the settings of the app, and the project folders that the Python tool writes.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelId {
    #[default]
    Magi2,
    Lingbot,
}

impl ModelId {
    pub const ALL: [Self; 2] = [Self::Magi2, Self::Lingbot];

    pub fn id(self) -> &'static str {
        match self {
            Self::Magi2 => "magi2",
            Self::Lingbot => "lingbot",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Magi2 => "MAGI-2",
            Self::Lingbot => "LingBot-Video",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Self::Magi2 => "Video with sound. Starts from the 113 GB compressed version. Non-commercial use only.",
            Self::Lingbot => "Video without sound. Starts from the 60 GB original and can also be compressed. Apache 2.0.",
        }
    }

    pub fn has_sound(self) -> bool {
        self == Self::Magi2
    }

    /// The folders that the user has to point to: key, label, explanation, file that has to be in it.
    pub fn folders(self) -> &'static [(&'static str, &'static str, &'static str, &'static str)] {
        match self {
            Self::Magi2 => &[
                ("nodes_dir", "MAGI-2-ComfyUI folder", "Alissonerdx's nodes, usually ComfyUI/custom_nodes/MAGI-2-ComfyUI", "requirements.txt"),
                ("models_dir", "ComfyUI models folder", "Usually ComfyUI/models, with the 113 GB model in diffusion_models", "diffusion_models"),
            ],
            Self::Lingbot => &[
                ("model_dir", "LingBot-Video model folder", "The download from Hugging Face, with the folder transformer in it", "transformer"),
                ("code_dir", "LingBot-Video code folder", "The code from GitHub, with the folder lingbot_video in it", "lingbot_video"),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Look {
    #[default]
    System,
    Light,
    Dark,
}

/// Settings that belong to this computer and not to a project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub python: String,
    pub look: Look,
    pub last_project: Option<PathBuf>,
    pub folders: BTreeMap<String, String>,
}

/// What the user chose for one project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Plan {
    pub model: ModelId,
    pub card_gb: f64,
    pub gpus: u32,
    pub protect: BTreeSet<String>,
    pub own_type: String,
    pub own_prompts: String,
    pub drop: u32,
    pub careful: bool,
    pub trials: u32,
    pub bits: u8,
    pub out: String,
}

impl Default for Plan {
    fn default() -> Self {
        let protect = crate::prompts::groups().iter().filter(|g| g.on).map(|g| g.id.to_owned()).collect();
        Self { model: ModelId::default(), card_gb: 8.0, gpus: 1, protect, own_type: "my videos".into(), own_prompts: String::new(), drop: 25, careful: false, trials: 60, bits: 2, out: String::new() }
    }
}

impl Plan {
    /// Every size and way of cutting has its own name, so that results can be compared and nothing is overwritten.
    pub fn cut_name(&self) -> String {
        if self.careful { format!("search{}", self.drop) } else { format!("quick{}", self.drop) }
    }
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

/// Writes next to the file first, so that a crash never leaves half a file.
pub fn write_json(path: &Path, data: &impl Serialize) -> io::Result<()> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let part = path.with_extension("part");
    fs::write(&part, serde_json::to_string_pretty(data)?)?;
    fs::rename(part, path)
}

#[derive(Clone, Debug, Deserialize)]
pub struct RunPrompt {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
    #[serde(rename = "use")]
    pub usage: String,
}

#[derive(Deserialize)]
struct Run {
    #[serde(default)]
    model: String,
    prompts: Vec<RunPrompt>,
}

#[derive(Clone, Debug, Deserialize)]
struct CutInfo {
    removed: f64,
    #[serde(default)]
    search: Option<Score>,
    #[serde(default)]
    plain_cut_score: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
struct Score {
    score: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Risk {
    pub kind: String,
    pub tested: u32,
    pub worst: Vec<f32>, // percent, one per kind of token; empty: not tested
}

#[derive(Clone, Debug)]
pub struct Cut {
    pub name: String,
    pub removed: f64,
    pub better_than_quick: Option<f64>, // the search changed the output this much less than the quick way, 0.27 = 27%
    pub columns: Vec<String>,
    pub risks: Vec<Risk>,
    pub pairs: Vec<Pair>,
}

#[derive(Clone, Debug)]
pub struct Pair {
    pub name: String,
    pub kind: String,
    pub text: String,
    pub before: PathBuf,
    pub after: PathBuf,
}

/// Everything the window shows about a project. Read again only after something changed.
#[derive(Clone, Debug, Default)]
pub struct Project {
    pub folder: PathBuf,
    pub model: Option<ModelId>,
    pub started: bool, // the prompts and the model are fixed from now on
    pub videos: usize,
    pub recorded: usize,
    pub tests: usize,
    pub cuts: Vec<Cut>,
}

impl Project {
    pub fn read(folder: &Path) -> Self {
        let mut out = Self { folder: folder.to_owned(), ..Self::default() };
        let Some(run) = read_json::<Run>(&folder.join("run.json")) else { return out };
        out.started = true;
        out.model = ModelId::ALL.into_iter().find(|m| m.id() == run.model);
        out.videos = run.prompts.len();
        out.tests = run.prompts.iter().filter(|p| p.usage == "test").count();
        out.recorded = run.prompts.iter().filter(|p| folder.join("full").join(format!("{}.json", p.name)).is_file()).count();
        let files = fs::read_dir(folder.join("cuts")).into_iter().flatten().flatten();
        let mut names: Vec<String> = files.filter_map(|f| f.file_name().to_str()?.strip_suffix(".pt").map(str::to_owned)).collect();
        names.sort();
        for name in names {
            let Some(info) = read_json::<CutInfo>(&folder.join("cuts").join(format!("{name}.json"))) else { continue };
            let (columns, risks) = parse_map(&fs::read_to_string(folder.join("cuts").join(format!("{name}_map.md"))).unwrap_or_default());
            let previews = folder.join("previews").join(&name);
            let pairs = run.prompts.iter().filter(|p| previews.join(format!("{}.json", p.name)).is_file()).map(|p| Pair {
                name: p.name.clone(),
                kind: p.kind.clone(),
                text: p.text.clone(),
                before: folder.join("full").join(format!("{}.mp4", p.name)),
                after: previews.join(format!("{}.mp4", p.name)),
            }).collect();
            let better = info.search.zip(info.plain_cut_score).filter(|(_, plain)| *plain > 0.0).map(|(best, plain)| 1.0 - best.score / plain);
            out.cuts.push(Cut { name, removed: info.removed, better_than_quick: better, columns, risks, pairs });
        }
        out
    }

    pub fn cut(&self, name: &str) -> Option<&Cut> {
        self.cuts.iter().find(|c| c.name == name)
    }
}

/// The table in a damage map of the tool.
fn parse_map(text: &str) -> (Vec<String>, Vec<Risk>) {
    let mut rows = text.lines().filter(|l| l.starts_with('|')).map(|l| l.trim_matches('|').split('|').map(|c| c.trim().to_owned()).collect::<Vec<_>>());
    let columns = rows.next().map(|h| h.into_iter().skip(2).collect()).unwrap_or_default();
    let risks = rows.skip(1).filter(|r| r.len() > 2).map(|r| Risk {
        kind: r[0].clone(),
        tested: r[1].parse().unwrap_or(0),
        worst: r[2..].iter().filter_map(|c| c.strip_suffix('%')?.parse().ok()).collect(),
    }).collect();
    (columns, risks)
}

/// "62.3 GB"
pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Free space where `path` is or will be.
pub fn free_space(path: &Path) -> Option<u64> {
    path.ancestors().find(|p| p.exists()).and_then(|p| fs4::available_space(p).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_damage_map() {
        let (columns, risks) = parse_map("# Damage map: a\n\ntext\n\n| Type of video | Tested | video | text |\n| --- | --- | --- | --- |\n| cars | 3 | 17.8% | 7.8% |\n| food | 0 | not tested | not tested |\n");
        assert_eq!(columns, ["video", "text"]);
        assert_eq!(risks, [Risk { kind: "cars".into(), tested: 3, worst: vec![17.8, 7.8] }, Risk { kind: "food".into(), tested: 0, worst: vec![] }]);
    }

    #[test]
    fn a_new_folder_is_an_empty_project() {
        let project = Project::read(Path::new("/does/not/exist"));
        assert!(!project.started && project.cuts.is_empty());
    }

    #[test]
    fn reads_what_the_tool_wrote() {
        let dir = tempfile::tempdir().unwrap();
        let w = |name: &str, text: &str| {
            let path = dir.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        };
        w("run.json", r#"{"model":"toy","prompts":[{"name":"a","type":"cars","use":"choose","text":"A"},{"name":"b","type":"cars","use":"test","text":"B"}]}"#);
        w("full/a.json", "{}");
        w("cuts/search25.pt", "");
        w("cuts/search25.json", r#"{"removed":0.25,"search":{"score":0.6},"plain_cut_score":0.8}"#);
        w("previews/search25/b.json", "{}");
        let p = Project::read(dir.path());
        assert_eq!((p.videos, p.recorded, p.tests), (2, 1, 1));
        let cut = p.cut("search25").unwrap();
        assert!((cut.better_than_quick.unwrap() - 0.25).abs() < 1e-9);
        assert_eq!(cut.pairs.len(), 1);
    }

    #[test]
    fn a_plan_survives_saving_and_older_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x/plan.json");
        let plan = Plan { drop: 30, careful: true, ..Plan::default() };
        write_json(&path, &plan).unwrap();
        assert_eq!(read_json::<Plan>(&path), Some(plan.clone()));
        assert_eq!(plan.cut_name(), "search30");
        fs::write(&path, r#"{"drop": 10}"#).unwrap();
        assert_eq!(read_json::<Plan>(&path), Some(Plan { drop: 10, ..Plan::default() }));
    }
}
