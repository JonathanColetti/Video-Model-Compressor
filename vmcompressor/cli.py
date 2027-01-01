"""Find out which experts of a video model can go, and what breaks without them.

  vmcompressor record  WORK --model magi2 --set nodes_dir=... --set models_dir=...
  vmcompressor cut     WORK --name lite25 --drop 0.25
  vmcompressor map     WORK --name lite25
  vmcompressor preview WORK --name lite25
  vmcompressor score   WORK --name lite25
  vmcompressor export  WORK --name lite25 --out models/diffusion_models/lite25

WORK is a folder. Commands that were stopped go on where they were."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vmcompressor import models
from vmcompressor.project import Project


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vmcompressor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str, named: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("work", help="folder of the project")
        if named:
            p.add_argument("--name", required=True, help="name of the cut")
        return p

    p = command("record", "make the videos with the full model and record its experts", named=False)
    p.add_argument("--model", choices=list(models.MODELS), required=True)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="setting of the model")
    p.add_argument("--prompts", default="standard", help="standard (default: vbench, cars, motion and some speech), vbench, cars, motion, stress, speech, benchmark (84 VBench prompts for score --vbench), "
                   "vbench_full (all 946), or your own file")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p = command("cut", "remove the least used experts")
    p.add_argument("--drop", type=float, required=True, help="0.25 removes a quarter")
    p = command("search", "search for the cut with the least damage (needs optuna, and cmaes for --algorithm cmaes)")
    p.add_argument("--drop", type=float, required=True, help="0.25 removes a quarter")
    p.add_argument("--trials", type=int, default=100, help="run it again with a higher number to go on after a stop")
    p.add_argument("--batch", type=int, default=12, help="trials per run of the model")
    p.add_argument("--prompts", type=int, help="prompts that every trial is measured on (default: one of every type, 4 of speech)")
    p.add_argument("--final-prompts", type=int, help="other prompts that decide between the best trials (default: the same number)")
    p.add_argument("--algorithm", default="tpe", choices=("tpe", "cmaes", "random"))
    p.add_argument("--start", nargs="+", default=[], metavar="CUT.json", help="try the settings of these earlier searches first")
    command("map", "show the risk for each type of video")
    p = command("preview", "make the test videos without the removed experts")
    p.add_argument("--only", nargs="+", help="names of prompts")
    p = command("score", "benchmark the previews against the full model")
    p.add_argument("--clip", action="store_true", help="add CLIP numbers (needs transformers, 600 MB download)")
    p.add_argument("--sound", action="store_true", help="add sound and speech checks (needs transformers, up to 2.2 GB download)")
    p.add_argument("--vbench", action="store_true", help="VBench's own scores (needs VBench and prompts from `--prompts benchmark` or `vbench_full`)")
    p = command("export", "write the smaller model")
    p.add_argument("--out", required=True, help="new folder for the model")
    p.add_argument("--bits", type=int, default=0, choices=(0, 2, 3, 4), help="also store the experts in this many bits (0: as they are). Only for lingbot: MAGI-2 is compressed already")
    for name in ("record", "preview", "search"):
        sub.choices[name].add_argument("--gpus", type=int, default=1, help="graphics cards that work at the same time, each with its own copy of the model")
    return ap


def settings(file: str) -> dict:
    """The best settings of an earlier search, from its CUT.json or CUT_search.json."""
    data = json.loads(Path(file).read_text(encoding="utf-8"))
    if "best" in data:  # every trial of a search
        return next(t["settings"] for t in data["trials"] if t["trial"] == data["best"])
    if "search" not in data:
        raise ValueError(f"{file} is not from a finished search")
    return data["search"]["settings"]


def run(a: argparse.Namespace) -> int:
    if a.command == "record":
        if any("=" not in item for item in a.set):
            raise ValueError("--set needs NAME=VALUE")
        project = Project.create(a.work, a.model, a.prompts, a.steps, a.seed, **dict(item.split("=", 1) for item in a.set))
        return int(bool(project.record(a.gpus)))
    project = Project(a.work)
    if a.command == "preview":
        return int(bool(project.preview(a.name, a.only, a.gpus)))
    if a.command == "export":
        before, after = project.export(a.name, a.out, a.bits)
        print(f"{a.out}: {before / 1e9:.1f} GB -> {after / 1e9:.1f} GB")
        return 0
    if a.command in ("map", "score"):
        print(project.map(a.name) if a.command == "map" else project.score(a.name, a.clip, a.sound, a.vbench))
        return 0
    if a.command == "cut":
        keep = project.cut(a.name, a.drop)
    else:
        keep = project.search(a.name, a.drop, a.trials, a.batch, a.prompts, a.final_prompts, a.algorithm, a.gpus, [settings(f) for f in a.start])
    print(f"{a.name}: {1 - float(keep.double().mean()):.1%} of the experts removed")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parser().parse_args(argv))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"vmcompressor: {exc}", file=sys.stderr)
        return 2
