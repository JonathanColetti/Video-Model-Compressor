//! The kinds of video a user can protect. The prompts are those of the Python tool, so there is one list for both.
use serde::{Deserialize, Serialize};

use crate::store::Plan;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prompt {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(rename = "use")]
    pub usage: String,
    pub text: String,
}

#[derive(Deserialize, Serialize)]
pub struct File {
    pub prompts: Vec<Prompt>,
}

pub struct Group {
    pub id: &'static str,
    pub title: &'static str,
    pub about: &'static str,
    pub on: bool,
    pub needs_sound: bool,
}

const fn group(id: &'static str, title: &'static str, about: &'static str) -> Group {
    Group { id, title, about, on: true, needs_sound: false }
}

const GROUPS: &[Group] = &[
    group("human", "People", "Faces, hands, everyday actions"),
    group("animal", "Animals", "Pets and wildlife"),
    group("motion", "Fast movement", "Sport, dance, a fast camera"),
    group("cars", "Cars", "Street traffic, close-ups"),
    group("vehicles", "Other vehicles", "Trains, boats, planes"),
    group("scenery", "Nature", "Mountains, sea, weather"),
    group("architecture", "Buildings", "Cities and interiors"),
    group("food", "Food", "Cooking and dishes"),
    group("plant", "Plants", "Flowers, trees, gardens"),
    group("lifestyle", "Daily life", "Work, home, hobbies"),
    Group { id: "speech", title: "Speech", about: "People who say a sentence", on: true, needs_sound: true },
];
const SPEECH: [(&str, usize); 2] = [("choose", 8), ("test", 4)]; // as in the tool's standard set

pub fn groups() -> &'static [Group] {
    GROUPS
}

/// The name of a kind of video as the user knows it
pub fn title(kind: &str) -> &str {
    GROUPS.iter().find(|g| g.id == kind).map_or(kind, |g| g.title)
}

/// The lines that the user wrote, without empty ones.
pub fn own_lines(plan: &Plan) -> Vec<&str> {
    plan.own_prompts.lines().map(str::trim).filter(|l| !l.is_empty()).collect()
}

/// The prompts for a plan. Of the user's own, every third one is kept apart to test with.
pub fn build(plan: &Plan) -> Vec<Prompt> {
    let files = [include_str!("../../vmcompressor/prompts/vbench.json"), include_str!("../../vmcompressor/prompts/cars.json"),
                 include_str!("../../vmcompressor/prompts/motion.json"), include_str!("../../vmcompressor/prompts/speech.json")];
    let all: Vec<Prompt> = files.iter().flat_map(|f| serde_json::from_str::<File>(f).expect("the built-in prompts are valid").prompts).collect();
    let mut out = vec![];
    for g in GROUPS.iter().filter(|g| plan.protect.contains(g.id) && (!g.needs_sound || plan.model.has_sound())) {
        if g.id == "speech" {
            for (usage, n) in SPEECH {
                out.extend(all.iter().filter(|p| p.kind == g.id && p.usage == usage).take(n).cloned());
            }
        } else {
            out.extend(all.iter().filter(|p| p.kind == g.id).cloned());
        }
    }
    let kind = Some(plan.own_type.trim()).filter(|t| !t.is_empty()).unwrap_or("my videos");
    for (i, text) in own_lines(plan).into_iter().enumerate() {
        let usage = if i % 3 == 2 { "test" } else { "choose" };
        out.push(Prompt { name: format!("own_{:03}", i + 1), kind: kind.into(), usage: usage.into(), text: text.into() });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ModelId;
    use std::collections::HashSet;

    #[test]
    fn every_group_has_prompts_to_choose_and_to_test() {
        for g in groups() {
            let plan = Plan { protect: [g.id.to_owned()].into(), ..Plan::default() };
            let got = build(&plan);
            for usage in ["choose", "test"] {
                assert!(got.iter().any(|p| p.usage == usage), "{} has nothing to {usage}", g.id);
            }
        }
    }

    #[test]
    fn same_as_the_standard_set_of_the_tool() {
        assert_eq!(build(&Plan::default()).len(), 86);
        assert!(build(&Plan { model: ModelId::Lingbot, ..Plan::default() }).iter().all(|p| p.kind != "speech"));
    }

    #[test]
    fn own_prompts_are_split_and_have_names_of_their_own() {
        let plan = Plan { own_prompts: "a cat\n\n  a dog \na bird\na fish".into(), ..Plan::default() };
        let got = build(&plan);
        let own: Vec<_> = got.iter().filter(|p| p.kind == "my videos").map(|p| (p.text.as_str(), p.usage.as_str())).collect();
        assert_eq!(own, [("a cat", "choose"), ("a dog", "choose"), ("a bird", "test"), ("a fish", "choose")]);
        assert_eq!(got.iter().map(|p| &p.name).collect::<HashSet<_>>().len(), got.len());
    }
}
