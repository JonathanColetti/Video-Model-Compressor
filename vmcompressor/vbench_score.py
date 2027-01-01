"""Scores from VBench's own code (https://github.com/Vchitect/VBench) for the videos of a project, before and after the cut.

VBench needs old versions of some packages, so give it its own environment. See "VBench scores" in the guide.
One video per prompt instead of VBench's five, so this compares two versions of a model. It is not an official VBench score.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

NEEDS_DETECTRON = ("object_class", "multiple_objects", "color", "spatial_relationship", "scene")
# VBench's name: ours. A tuple in the results is (score, one result per video).
NAMES = {"subject_consistency": "Subject stays the same", "background_consistency": "Background stays the same", "motion_smoothness": "Smooth motion",
         "dynamic_degree": "Videos that move", "human_action": "Right action", "temporal_flickering": "No flicker", "temporal_style": "Camera and pace as asked",
         "overall_consistency": "Matches the prompt", "appearance_style": "Style as asked", "imaging_quality": "Picture quality", "aesthetic_quality": "Looks good",
         "object_class": "Right object", "multiple_objects": "Several objects", "color": "Right colour", "spatial_relationship": "Right position", "scene": "Right place"}


def lay_out(prompts: list[dict], videos: Path, out: Path) -> Path:
    """Copy the videos under the names that VBench expects, and list the prompts that there are. Returns the list.
    Two pairs of VBench's prompts have the same short text: their videos become number 0 and 1 of it, and both count for both."""
    folder = out / "videos"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    info = []
    for p in prompts:
        number = sum(i["prompt_en"] == p["short"] for i in info)
        shutil.copyfile(videos / f"{p['name']}.mp4", folder / f"{p['short']}-{number}.mp4")
        info.append({"prompt_en": p["short"], "dimension": p["dimensions"], **({"auxiliary_info": p["auxiliary_info"]} if "auxiliary_info" in p else {})})
    path = out / "prompts.json"
    path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return path


def dimensions(prompts: list[dict]) -> list[str]:
    """What can be scored with these prompts on this computer."""
    skip = [] if importlib.util.find_spec("detectron2") else [*NEEDS_DETECTRON]
    if not importlib.util.find_spec("fairscale"):
        skip.append("scene")
    asked = {d for p in prompts for d in p["dimensions"]}
    return [d for d in NAMES if d in asked and d not in skip]


def measure(prompts: list[dict], videos: Path, out: Path) -> dict[str, float]:
    """{dimension: score from 0 to 1} for one folder of videos."""
    import torch
    from vbench import VBench

    listed = lay_out(prompts, videos, out)
    VBench(torch.device("cuda"), str(listed), str(out)).evaluate(str(out / "videos"), "scores", dimension_list=dimensions(prompts))
    return {d: float(r[0]) for d, r in json.loads((out / "scores_eval_results.json").read_text(encoding="utf-8")).items()}


def table(prompts: list[dict], before: dict[str, float], after: dict[str, float]) -> str:
    lines = ["| VBench | Videos | Before the cut | After the cut | Change |", "| --- | ---: | ---: | ---: | ---: |"]
    for d in before:
        n = sum(d in p["dimensions"] for p in prompts)
        lines.append(f"| {NAMES[d]} (`{d}`) | {n} | {before[d]:.1%} | {after[d]:.1%} | {100 * (after[d] - before[d]):+.1f} |")
    return "\n".join([*lines, "", "One video per prompt, not VBench's five: good for comparing these two, not an official VBench score."])
