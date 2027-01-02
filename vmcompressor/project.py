"""A project is one folder: the recorded videos, the cuts and the reports of one model."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from vmcompressor import experts, models, score
from vmcompressor.parallel import Cards, OneCard

PROMPT_SETS = Path(__file__).resolve().parent / "prompts"
BUILT_IN = ("vbench", "cars", "motion", "stress", "speech", "benchmark", "vbench_full")
SPOKEN = 4  # spoken sentences for every prompt of another type in a search: one sentence alone says little


def _read(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing: {path}. Run the earlier steps first")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(data if isinstance(data, str) else json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def load_prompts(source: str | Path) -> list[dict]:
    """``source``: "standard" (vbench, cars, motion and some of the speech), one of ``BUILT_IN`` or the path of your own file."""
    if str(source) == "standard":
        speech = load_prompts("speech")
        some = [p for use, n in (("choose", 8), ("test", 4)) for p in [p for p in speech if p["use"] == use][:n]]
        return load_prompts("vbench") + load_prompts("cars") + load_prompts("motion") + some
    path = PROMPT_SETS / f"{source}.json" if str(source) in BUILT_IN else Path(source)
    prompts = _read(path)["prompts"]
    for p in prompts:
        if gone := [k for k in ("name", "type", "use", "text") if k not in p]:
            raise ValueError(f"{path}: {p.get('name', 'a prompt')} has no {', '.join(gone)}")
    names = [p["name"] for p in prompts]
    if len(set(names)) != len(names) or any(p["use"] not in ("choose", "test") or set("/\\") & set(p["name"]) for p in prompts):
        raise ValueError(f"{path}: every prompt needs its own name without / or \\, and `use` has to be choose or test")
    return prompts


class Project:
    """
    >>> project = Project.create("work", model="magi2", nodes_dir="...", models_dir="...")
    >>> project.record()
    >>> project.cut("lite25", drop=0.25)
    >>> print(project.map("lite25"))
    """

    def __init__(self, folder: str | Path) -> None:
        """Open a project that exists. Use `Project.create` for a new one."""
        self.folder = Path(folder)
        self.run = _read(self.folder / "run.json")
        self.model_class = models.get(self.run["model"])
        self._model = None

    @classmethod
    def create(cls, folder: str | Path, model: str, prompts: str | Path = "standard", steps: int = 8, seed: int = 42, **options) -> "Project":
        """Start a project, or open it again if everything is the same. ``options`` belong to the model, see models/."""
        run = {"model": model, "options": models.get(model).check(options), "seed": seed, "steps": steps, "prompts": load_prompts(prompts)}
        path = Path(folder) / "run.json"
        if path.is_file() and _read(path) != run:
            raise ValueError(f"{folder} was made with other settings or prompts: use a new folder")
        _write(path, run)
        return cls(folder)

    @property
    def model(self):
        """The model, loaded when it is needed for the first time."""
        if self._model is None:
            self._model = self.model_class(**self.run["options"])
        return self._model

    def _cards(self, gpus: int, jobs: int):
        if gpus < 1:
            raise ValueError("At least 1 graphics card is needed")
        gpus = min(gpus, jobs)
        return Cards(self.model_class, self.run["options"], gpus) if gpus > 1 else OneCard(self.model)

    # ---- the steps ---

    def record(self, gpus: int = 1) -> list[str]:
        """Make every video with the full model and record the experts. Returns the names that failed.
        ``gpus``: how many graphics cards work at the same time. Each needs its own memory, also `ram_cache_gb`."""
        return self._make(self.folder / "full", self.run["prompts"], None, True, gpus)

    def cut(self, name: str, drop: float) -> torch.Tensor:
        """Remove the least used experts. ``drop=0.25`` removes a quarter of every head."""
        self._new(name)
        used = self._usage("choose")
        keep = experts.choose(list(used.values()), drop, self.model_class.active)
        self._save(name, keep, used, {})
        return keep

    def search(self, name: str, drop: float, trials: int = 100, batch: int = 12, prompts: int | None = None, final_prompts: int | None = None, algorithm: str = "tpe", gpus: int = 1,
               start: list[dict] | None = None) -> torch.Tensor:
        """Search for the cut of this size that changes the model's output least. Only `choose` prompts are used, from every
        type of video in turn (None: one of every type, and 4 spoken sentences). The best trials are measured again on ``final_prompts`` others, and that decides.
        The plain cut is trial 0, so a search cannot hide that it did not help. If it stops, the same call goes on.
        ``start``: settings to try first, for example those of an earlier search."""
        from vmcompressor.search import search

        self._new(name)
        used = self._usage("choose")
        types = {p["name"]: p["type"] for p in self.run["prompts"]}
        by_type: dict[str, list[dict]] = {}
        for p in self.run["prompts"]:
            if p["name"] in used:
                by_type.setdefault(p["type"], []).append(p)
        size = {kind: SPOKEN if kind == "speech" else 1 for kind in by_type}
        turns = [p for i in range(max(map(len, by_type.values()), default=0)) for kind, group in by_type.items() for p in group[i * size[kind]:(i + 1) * size[kind]]]
        prompts = sum(size.values()) if prompts is None else prompts
        final_prompts = sum(size.values()) if final_prompts is None else final_prompts
        if not turns or prompts < 1 or final_prompts < 0:
            raise ValueError("The search needs recorded `choose` prompts")
        unseen = [kind for kind in by_type if kind not in {p["type"] for p in turns[:prompts]}]
        if unseen:
            print(f"Careful: no trial is measured on {', '.join(unseen)}, so the search cannot see damage there. Use at least {sum(size.values())} prompts.", flush=True)
        path = self._cut_path(name, "_search.json")
        cards = self._cards(gpus, len(turns[:prompts]))
        try:
            keep, result = search(self.model_class, cards, list(used.values()), [types[n] == "speech" for n in used], drop, turns[:prompts], turns[prompts:prompts + final_prompts], self.run["seed"],
                                  self.run["steps"], trials, batch, algorithm, start or [], _read(path) if path.is_file() else None, lambda data: _write(path, data))
        finally:
            cards.close()
        plain, best = result["trials"][0], next(r for r in result["trials"] if r["trial"] == result["best"])
        self._save(name, keep, used, {"search": best, "plain_cut_score": plain["score"], "plain_cut_final_score": plain.get("final_score")})
        return keep

    def map(self, name: str) -> str:
        """Damage map: the risk for each type of video, measured on `test` prompts only."""
        keep, info, kinds, used = self.load_cut(name), _read(self._cut_path(name, ".json")), self.model_class.kinds, self._usage("test")
        rows = []
        for kind in dict.fromkeys(p["type"] for p in self.run["prompts"]):
            each = [experts.lost(used[p["name"]], keep) for p in self.run["prompts"] if p["type"] == kind and p["name"] in used]
            rows.append((kind, len(each), [max(column) for column in zip(*each)]))
        rows.sort(key=lambda r: -r[2][0] if r[2] else 1)
        lines = [f"# Damage map: {name}", "",
                 f"{info['removed']:.0%} of the experts removed, chosen with {len(info['chosen_with'])} prompts and measured on {len(used)} others.",
                 "The numbers are router weight that fell on removed experts, for the worst video of each type. This is a risk, not visible damage: "
                 "make a preview and look.", "", "| Type of video | Tested | " + " | ".join(kinds) + " |", "|" + " --- |" * (2 + len(kinds))]
        lines += [f"| {kind} | {n} | " + " | ".join(f"{x:.1f}%" for x in worst or []) + ("" if worst else " | ".join(["not tested"] * len(kinds))) + " |"
                  for kind, n, worst in rows]
        return self._report(name, "map", lines)

    def preview(self, name: str, only: list[str] | None = None, gpus: int = 1) -> list[str]:
        """Make the `test` videos (or ``only`` these) without the removed experts. Returns the names that failed."""
        unknown = set(only or []) - {p["name"] for p in self.run["prompts"]}
        if unknown:
            raise ValueError(f"Unknown prompts: {', '.join(sorted(unknown))}")
        prompts = [p for p in self.run["prompts"] if (p["name"] in only if only else p["use"] == "test")]
        return self._make(self.folder / "previews" / name, prompts, self.load_cut(name), False, gpus)

    def score(self, name: str, clip: bool = False, sound: bool = False, vbench: bool = False) -> str:
        """Benchmark the previews against the full model. ``clip`` and ``sound`` add numbers from other models.
        ``vbench`` gives VBench's own scores instead, for the prompts "benchmark" or "vbench_full"."""
        full, cut = self.folder / "full", self.folder / "previews" / name
        done = [p for p in self.run["prompts"] if (full / f"{p['name']}.json").is_file() and (cut / f"{p['name']}.json").is_file()]
        if not done:
            raise FileNotFoundError(f"No previews in {cut}: make them first")
        if vbench:
            from vmcompressor import vbench_score

            done = [p for p in done if "dimensions" in p]
            if not done:
                raise ValueError("VBench scores need `record --prompts benchmark` (84 prompts) or `--prompts vbench_full` (946)")
            before, after = (vbench_score.measure(done, folder, self.folder / "vbench" / label) for folder, label in ((full, "full"), (cut, name)))
            return self._report(name, "vbench", [vbench_score.table(done, before, after)])
        extra: dict[str, dict] = {f"{p['name']}.mp4": {} for p in done}
        notes: dict[str, list[str]] = {}
        if clip:
            from vmcompressor.clip import Clip

            measure = Clip()
            for p in done:
                a, b = (measure(folder / f"{p['name']}.mp4", p.get("short", p["text"])) for folder in (full, cut))
                extra[f"{p['name']}.mp4"] |= {"Matches prompt (CLIP)": f"{a[0]:.1f} → {b[0]:.1f}", "Steady scene (CLIP)": f"{a[1]:.1f} → {b[1]:.1f}"}
        if sound:
            from vmcompressor.sound import Sound

            hear = Sound()
            for p in done:
                file = f"{p['name']}.mp4"
                columns, notes[file] = hear(full / file, cut / file, p["text"])
                extra[file] |= columns
        return self._report(name, "scores", [score.table([(full / f"{p['name']}.mp4", cut / f"{p['name']}.mp4") for p in done], extra, notes)])

    def export(self, name: str, out: str | Path, bits: int = 0) -> tuple[int, int]:
        """Write a smaller checkpoint to the folder ``out``, with the experts in ``bits`` bits (0: as they are). Returns the size before and after, in bytes."""
        removed = _read(self._cut_path(name, ".json"))["removed"]
        note = {"modified_with": "Video Model Compressor", "modification": f"{removed:.1%} of the experts removed, " + (f"the others stored in {bits} bits" if bits else "other weights unchanged")}
        return self.model_class.export(self.run["options"], self.load_cut(name), Path(out), note, bits)

    def load_cut(self, name: str) -> torch.Tensor:
        """The cut as a bool tensor [layer, head, expert], True = the expert stays."""
        path = self._cut_path(name, ".pt")
        if not path.is_file():
            raise FileNotFoundError(f"Missing: {path}. Make the cut first")
        return torch.load(path, weights_only=True)

    # ---- files ---

    def _cut_path(self, name: str, ending: str) -> Path:
        return self.folder / "cuts" / f"{name}{ending}"

    def _new(self, name: str) -> None:
        if self._cut_path(name, ".pt").exists():
            raise FileExistsError(f"{self._cut_path(name, '.pt')} exists: choose another name")

    def _save(self, name: str, keep: torch.Tensor, used: dict, extra: dict) -> None:
        path = self._cut_path(name, ".pt")
        path.parent.mkdir(exist_ok=True)
        torch.save(keep, path)
        _write(self._cut_path(name, ".json"), {"removed": 1 - float(keep.double().mean()), "experts_per_head": keep.shape[-1],
                                               "kept_per_layer": keep[:, 0].sum(-1).tolist(), "chosen_with": list(used), **extra})

    def _report(self, name: str, kind: str, lines: list[str]) -> str:
        text = "\n".join(lines) + "\n"
        _write(self._cut_path(name, f"_{kind}.md"), text)
        return text

    def _usage(self, use: str) -> dict[str, torch.Tensor]:
        return {p["name"]: torch.load(path, weights_only=True).double() for p in self.run["prompts"]
                if p["use"] == use and (path := self.folder / "usage" / f"{p['name']}.pt").is_file()}

    def _make(self, folder: Path, prompts: list[dict], keep: torch.Tensor | None, save_usage: bool, gpus: int) -> list[str]:
        failed = []
        folder.mkdir(parents=True, exist_ok=True)
        todo = [p for p in prompts if not (folder / f"{p['name']}.json").is_file()]  # the others were finished earlier
        if not todo:
            return failed
        print(f"{len(todo)} videos to make", flush=True)
        jobs = [(p["text"], self.run["seed"], self.run["steps"], folder / f"{p['name']}.mp4", keep) for p in todo]
        cards = self._cards(gpus, len(todo))
        try:
            for done, (i, (row, usage)) in enumerate(cards.run("generate", jobs), 1):
                name = todo[i]["name"]
                print(f"[{done}/{len(todo)}] {name}" + (f" failed: {row['failed']}" if "failed" in row else ""), flush=True)
                if "failed" in row:
                    failed.append(name)
                    continue
                if save_usage:
                    (self.folder / "usage").mkdir(exist_ok=True)
                    torch.save(usage.float(), self.folder / "usage" / f"{name}.pt")
                _write(folder / f"{name}.json", row)
        finally:
            cards.close()
        return failed
