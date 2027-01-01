"""The stock MAGI-2-ComfyUI backend without ComfyUI, for models/magi2.py. Also a test of its own, see docs/low-vram-test.md:

    python -m vmcompressor.models.magi2_backend check --nodes-dir MAGI-2-ComfyUI --models-dir models

Two questions about MAGI-2 on small graphics cards.

  check   Is this PC ready? Card, RAM, disk space, SSD speed, missing files.
  run     Does it fit on an N GB card, and how long does it take? Also records which experts the model uses.
  prune   What would a video look like if the least used experts were gone? Compared with the video from ``run``.

``--card-gb 8`` makes a larger card behave like an 8 GB one: allocations above the limit fail and the backend sees a
smaller card. It limits memory only. The speed stays that of your real card, so call such times "8 GB limit on a ...".

``prune`` hides experts from the router. It shows the quality of a smaller model, not its speed: all experts are still read.
The expert score is the router weight, not the size of the expert's output, so it is a first estimate, not full REAP.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path

import torch

from vmcompressor import experts as shared

MODALITIES = ("video", "audio", "text")
NOT_FOR_US_GB = 0.6  # part of a card that the driver, the CUDA context and a light desktop take
DMD2 = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
PROMPTS = {
    "portrait": "A close-up of an elderly fisherman with a weathered face and grey beard, looking out to sea at golden hour. "
                "Wind moves his hair and the collar of his wool sweater. Handheld camera, natural light. Sound of waves and gulls.",
    "talking": "A young woman in a yellow raincoat looks into the camera and says: \"I can't believe this works on my little computer!\" "
               "Then she laughs. Medium shot, city park, overcast light. Clear voice, light wind.",
    "dog": "A golden retriever runs through shallow water on a beach toward the camera, splashing, wet fur, late afternoon sun. "
           "Tracking shot. Sound of splashing water.",
    "street": "A rainy city street at night with neon signs reflected in puddles. People with umbrellas walk past a small noodle shop, "
              "steam rises from the kitchen. Slow dolly forward. Sound of rain and distant traffic.",
}

# Three different scenes per theme: a cut is made with two of them and measured on the third.
THEMES = {
    "people": {
        "people_chef": "A chef in a white jacket tastes soup from a wooden spoon in a busy restaurant kitchen, nods and smiles. Close-up, warm light. Sound of sizzling pans.",
        "people_dance": "Two teenagers dance on a rooftop at noon, spinning and laughing, wide shot, bright sun, handheld camera. Upbeat music.",
        "people_office": "A man in a grey suit sits at a desk and says: \"We need to talk about the budget.\" Medium shot, office, cool window light. Clear voice.",
    },
    "animals": {
        "animals_fox": "A red fox trots through deep snow in a birch forest, stops and listens, breath visible. Telephoto shot, soft morning light. Quiet wind.",
        "animals_parrot": "A green parrot on a jungle branch cracks a nut and ruffles its feathers. Macro shot, shallow depth of field. Rainforest sounds.",
        "animals_horses": "A herd of wild horses gallops across a dusty plain at sunset, aerial tracking shot. Thundering hooves.",
    },
    "places": {
        "places_harbor": "An old harbor town at dawn, fishing boats rock gently, mist over the water, no people. Slow aerial shot. Creaking wood and water.",
        "places_train": "A high-speed train crosses a concrete bridge over a green valley, wide static shot, clear noon light. Rushing train sound.",
        "places_market": "Empty market street in an old stone city after rain, lanterns lit, wet cobblestones, slow dolly forward. Dripping water.",
    },
}
PROMPTS.update({name: text for theme in THEMES.values() for name, text in theme.items()})


# ---- the card and the PC ----------------------------------------------------------------------------------------------


def limit_card(gb: float) -> None:
    """Make this process see and use a card of ``gb``."""
    real_info, real_props = torch.cuda.mem_get_info, torch.cuda.get_device_properties
    total = real_props(0).total_memory
    usable = int((gb - NOT_FOR_US_GB) * 2**30)
    if usable >= total:
        raise SystemExit(f"--card-gb {gb:g}: this card has only {total / 2**30:.1f} GB")
    torch.cuda.set_per_process_memory_fraction(usable / total, 0)

    def mem_get_info(device=None):
        return max(0, min(real_info(device)[0], usable - torch.cuda.memory_reserved(device))), int(gb * 2**30)

    class Props:
        total_memory = int(gb * 2**30)

        def __init__(self, props):
            self._props = props

        def __getattr__(self, name):
            return getattr(self._props, name)

    torch.cuda.mem_get_info = mem_get_info
    torch.cuda.get_device_properties = lambda device=None: Props(real_props(device))


def available_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


def bytes_from_disk() -> int:
    """Bytes this process really read from the disk (Linux only)."""
    try:
        return int(Path("/proc/self/io").read_text(encoding="utf-8").split("read_bytes:")[1].split()[0])
    except (OSError, IndexError, ValueError):
        return 0


class Watch:
    """Time, card memory, free RAM and disk reads of one stage."""

    def __enter__(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.start, self.disk, self.low = time.time(), bytes_from_disk(), available_ram_gb()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._look, daemon=True)
        self.thread.start()
        return self

    def _look(self):
        while not self.done.wait(0.5):
            self.low = min(self.low, available_ram_gb())

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        self.result = {
            "seconds": round(time.time() - self.start, 1),
            "peak_card_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "lowest_free_ram_gb": round(self.low, 1),
            "read_from_disk_gb": round((bytes_from_disk() - self.disk) / 1e9, 1),
        }
        return False


# ---- which experts are used -------------------------------------------------------------------------------------------


class Experts:
    """Counts the router's choices, and can hide experts from it. Works for every backend path that uses ``_route``."""

    def __init__(self, tr) -> None:
        self.weight: torch.Tensor | None = None  # [layer, modality, head, expert]: sum of router weights
        self.count: torch.Tensor | None = None  # the same, number of times chosen
        self.keep: torch.Tensor | None = None  # [layer, head, expert] bool; None: all
        self.recording = True
        self.sizes, self.valid_rows, self.offset = None, None, {}
        self.moe_layers: list[int] = []
        me = self
        make_model, make_ctx, route = tr.Magi2Transformer.__init__, tr.ForwardContext.__init__, tr.MultiHeadMoE._route

        def model_init(model, *a, **kw):
            make_model(model, *a, **kw)
            me.moe_layers = []
            for i, layer in enumerate(model.block.layers):
                moe = getattr(layer.mlp, "moe_mlp", None)
                if moe is not None:
                    moe.expert_log_index = len(me.moe_layers)
                    me.moe_layers.append(i)

        def ctx_init(ctx, modality, valid):
            make_ctx(ctx, modality, valid)
            me.sizes, me.valid_rows, me.offset = list(ctx.sizes), ctx.perm < valid, {}

        def logged_route(moe, x):
            layer = getattr(moe, "expert_log_index", None)
            if layer is None:
                raise RuntimeError("the model was built before the expert log was installed")
            if me.keep is None:
                probs, ids = route(moe, x)
            else:
                bias = moe.router.expert_bias
                hidden = (~me.keep[layer]).flatten().to(bias.device)
                moe.router.expert_bias = bias.masked_fill(hidden, -1e9)
                try:
                    probs, ids = route(moe, x)
                finally:
                    moe.router.expert_bias = bias
            if me.recording:
                me._add(layer, moe, probs, ids)
            return probs, ids

        tr.Magi2Transformer.__init__, tr.ForwardContext.__init__, tr.MultiHeadMoE._route = model_init, ctx_init, logged_route

    def start(self) -> None:
        self.weight = self.count = None

    def _add(self, layer: int, moe, probs, ids) -> None:
        heads, rows, _ = ids.shape
        E = moe.num_experts
        if self.weight is None:
            shape = (len(self.moe_layers), len(MODALITIES), heads, E)
            self.weight = torch.zeros(shape, dtype=torch.float64)
            self.count = torch.zeros(shape, dtype=torch.float64)
        first = self.offset.get(layer, 0)  # long videos arrive in parts, in order
        real = self.valid_rows[first : first + rows]
        if real.shape[0] != rows:
            raise RuntimeError(f"expert log: rows {first}:{first + rows} of {self.valid_rows.shape[0]}")
        base = (torch.arange(heads, device=ids.device) * E)[:, None, None]
        start = 0
        for m, size in enumerate(self.sizes):
            lo, hi = max(first, start) - first, min(first + rows, start + size) - first
            if hi > lo:
                chosen = real[lo:hi].to(ids.device)
                if bool(chosen.any()):
                    at = (ids[:, lo:hi][:, chosen] + base).flatten()
                    w = probs[:, lo:hi][:, chosen].flatten().double()
                    self.weight[layer, m] += torch.bincount(at, w, minlength=heads * E).view(heads, E).cpu()
                    self.count[layer, m] += torch.bincount(at, minlength=heads * E).view(heads, E).cpu()
            start += size
        self.offset[layer] = first + rows if first + rows < self.valid_rows.shape[0] else 0


def choose(weights: list[torch.Tensor], drop: float) -> torch.Tensor:
    """[layer, head, expert] True = keep. Every head loses the same number. An expert counts as much as its largest share
    in video, audio or text, so that the few experts that matter for sound or text are not lost among the video tokens."""
    try:
        return shared.choose(weights, drop, active=8)
    except ValueError as e:
        raise SystemExit(f"--drop: {e}")


def lost(weight: torch.Tensor, keep: torch.Tensor) -> dict[str, float]:
    """Part of the router weight of a video that fell on experts outside ``keep``, in percent."""
    return dict(zip(MODALITIES, shared.lost(weight, keep)))


def expert_report(usage: dict[str, dict], sizes: tuple[float, float]) -> tuple[list[str], list[dict]]:
    names, (all_gb, moe_gb) = list(usage), sizes
    used = sum(usage[n]["count"] for n in names).sum(dim=1)
    never = float((used == 0).double().mean()) * 100
    lines = ["## Which experts are used", "", f"Never used in {len(names)} video(s): **{never:.1f}%** of the experts.", ""]
    rows = []
    lines += ["| Experts removed | Model size | Lost router weight: video | audio | text |", "| ---: | ---: | ---: | ---: | ---: |"]
    for drop in (0.1, 0.25, 0.4, 0.5):
        worst = {m: 0.0 for m in MODALITIES}
        for n in names:  # choose with the other prompts, measure on this one
            others = [usage[o]["weight"] for o in names if o != n] or [usage[n]["weight"]]
            for m, v in lost(usage[n]["weight"], choose(others, drop)).items():
                worst[m] = max(worst[m], v)
        size = all_gb - moe_gb * drop
        rows.append({"drop": drop, "size_gb": round(size, 1), "lost_percent": worst})
        lines.append(f"| {drop:.0%} | {size:.0f} GB | " + " | ".join(f"{worst[m]:.1f}%" for m in MODALITIES) + " |")
    how = ("Each prompt was left out of the choice and then measured; the worst one is shown."
           if len(names) > 1 else "**Only one prompt: chosen and measured on the same video, so these numbers are too good.**")
    lines += ["", how, f"If use were equal, removing 25% would lose 25%. Of {all_gb:.0f} GB, {moe_gb:.0f} GB are experts."]
    return lines, rows


def theme_report(usage: dict[str, dict]) -> tuple[list[str], list[dict]]:
    """Does a cut made for a theme work for a new video of that theme, and what does it do to the other themes?"""
    themes = {t: [n for n in names if n in usage] for t, names in THEMES.items()}
    themes = {t: n for t, n in themes.items() if len(n) == len(THEMES[t])}
    if len(themes) < 2:
        return [], []
    lines = ["", "## A model for one theme", "", "Lost router weight of the video tokens. Every cut is made without the video that it is measured on.", "",
             "| Removed | Made for | New video of the theme | Other themes | Cut made with other themes |", "| ---: | --- | ---: | ---: | ---: |"]
    rows = []
    for drop in (0.1, 0.25, 0.4, 0.5):
        for theme, names in themes.items():
            own, other, general = [], [], []
            for i, n in enumerate(names):
                tuned = choose([usage[o]["weight"] for o in names if o != n], drop)
                own.append(lost(usage[n]["weight"], tuned)["video"])
                other += [lost(usage[o]["weight"], tuned)["video"] for t, ns in themes.items() if t != theme for o in ns]
                mixed = [usage[ns[i]]["weight"] for t, ns in themes.items() if t != theme][: len(names) - 1]
                general.append(lost(usage[n]["weight"], choose(mixed, drop))["video"])
            row = {"drop": drop, "theme": theme, "own": own, "other": other, "general": general}
            rows.append(row)
            lines.append(f"| {drop:.0%} | {theme} | " + " | ".join(f"{sum(v) / len(v):.1f}%" for v in (own, other, general)) + " |")
    return lines + ["", "The last column is the control: the same number of videos, but none of this theme."], rows


# ---- files ------------------------------------------------------------------------------------------------------------


def model_sizes(model: Path) -> tuple[float, float]:
    """(all, routed experts) in GB, from the headers only."""
    total = experts = 0
    for f in sorted(model.glob("*.safetensors")) if model.is_dir() else [model]:
        with f.open("rb") as fh:
            header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for name, info in header.items():
            if name != "__metadata__":
                size = info["data_offsets"][1] - info["data_offsets"][0]
                total += size
                experts += size if ".moe_mlp.W_" in name else 0
    return total / 1e9, experts / 1e9


def files(args) -> dict[str, Path]:
    m = args.models_dir
    return {
        "model": args.model or m / "diffusion_models" / "qtip_15_mix_sharded",
        "audio statistics": m / "diffusion_models" / "audio_latent_stats.safetensors",
        "text encoder": m / "text_encoders" / "qwen3.5_27b_w4a8_int.safetensors",
        "tokenizer": m / "text_encoders" / "Qwen3.5-27B",
        "video decoder": m / "vae" / "turbo_vae",
        "audio decoder": m / "vae" / "ear_vae",
        "turbo LoRA": args.lora or m / "loras" / DMD2,
    }


def missing(found: dict[str, Path]) -> list[str]:
    out = [f"{k}: {p}" for k, p in found.items() if not p.exists()]
    index = found["model"] / "model.safetensors.index.json"
    if found["model"].is_dir():
        if not index.is_file():
            out.append(f"model index: {index}")
        else:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            gone = [s for s in shards if not (found["model"] / s).is_file()]
            if gone:
                out.append(f"model: {len(gone)} of {len(shards)} files")
    return out


def load_backend(nodes: Path):
    """The backend without ComfyUI: importing the node package itself would need ComfyUI."""
    if not (nodes / "backend" / "pipeline.py").is_file():
        raise SystemExit(f"--nodes-dir: {nodes} is not a MAGI-2-ComfyUI folder")
    loaded = sys.modules.get("magi2_low_vram_backend")
    if loaded is not None and loaded.__path__ != [str(nodes / "backend")]:
        raise SystemExit(f"Already running with {loaded.__path__[0]}: start Python again to use {nodes}")
    pkg = loaded or types.ModuleType("magi2_low_vram_backend")
    pkg.__path__ = [str(nodes / "backend")]
    sys.modules[pkg.__name__] = pkg
    pipe = importlib.import_module(f"{pkg.__name__}.pipeline")
    pipe.ensure_magi2_imports(nodes / "backend" / "native")
    return pipe, importlib.import_module(f"{pkg.__name__}.native.transformer")


def save_mp4(images, audio, fps: float, path: Path) -> None:
    wav, sr = audio["waveform"][0].clamp(-1, 1).mul(32767).short().T.contiguous().numpy(), int(audio["sample_rate"])
    tmp = path.with_suffix(".wav")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(wav.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(wav.tobytes())
    _, h, w_, _ = images.shape
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_}x{h}", "-r", f"{fps:g}",
                        "-i", "-", "-i", str(tmp), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                       input=images.clamp(0, 1).mul(255).round().byte().numpy().tobytes(), check=True)
    finally:
        tmp.unlink(missing_ok=True)


def side_by_side(left: Path, right: Path, out: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(left), "-i", str(right), "-filter_complex", "[0:v][1:v]hstack[v]",
                    "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy", str(out)], check=True)


# ---- commands ---------------------------------------------------------------------------------------------------------


def one_video(args, pipe, found: dict[str, Path], prompt: str, steps: int, path: Path) -> dict:
    """Text, video, decoding: each measured. A failure is a result too and does not stop the other videos."""
    native, row = args.nodes_dir / "backend" / "native", {"steps": steps, "file": path.name}
    stage = "text"
    ticks: list[float] = []
    plan: dict = {}
    try:
        with Watch() as w:
            cond = pipe.encode_text(found["text encoder"], prompt, native, tokenizer_override=str(found["tokenizer"]))
        row["text"] = w.result
        stage = "video"

        def progress(cur, total, *_, **__):
            if cur % max(1, total // steps) == 0:
                ticks.append(time.time())

        bundle = {"model_path": found["model"], "code_dir": native,
                  "swap": pipe.SwapConfig(vram_preset="Auto (Detect GPU)", ram_cache_gb=args.ram_cache_gb),
                  "loras": [{"path": found["turbo LoRA"], "strength": 1.0, "skip_layers": "auto"}]}
        with Watch() as w:
            samples = pipe.sample_latents(bundle, cond, args.width, args.height, args.seconds, 12.5, steps, 8, args.seed,
                                          progress_cb=progress, plan_cb=plan.update)
        row["video"] = w.result
        row["seconds_per_step"] = [round(b - a, 1) for a, b in zip(ticks, ticks[1:])]
        row["memory_plan"] = plan
        stage = "decode"
        with Watch() as w:
            images, audio, fps = pipe.decode_samples(samples, found["video decoder"], found["audio decoder"], tile_size=-1,
                                                     audio_stats_override=str(found["audio statistics"]))
        row["decode"] = w.result
        stage = "saving"
        save_mp4(images, audio, fps, path)
        row["total_seconds"] = round(sum(row[s]["seconds"] for s in ("text", "video", "decode")), 1)
        row["peak_card_gb"] = max(row[s]["peak_card_gb"] for s in ("text", "video", "decode"))
    except torch.cuda.OutOfMemoryError as exc:
        row["failed"] = f"the card was full during: {stage}"
        print(f"[FAILED] {row['failed']}: {str(exc)[:200]}", flush=True)
    except subprocess.CalledProcessError as exc:
        row["failed"] = f"ffmpeg: {exc}"
        print(f"[FAILED] {row['failed']}", flush=True)
    torch.cuda.empty_cache()
    return row


def cmd_check(args) -> int:
    found = files(args)
    gone = missing(found)
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    print(f"Card: {props.name}, {props.total_memory / 2**30:.1f} GB" if props else "Card: no CUDA card found")
    if props and props.total_memory / 2**30 > args.card_gb + 0.5:
        print(f"      limited to {args.card_gb:g} GB for the test; speed stays that of the {props.name}")
    print(f"RAM:  {available_ram_gb():.0f} GB available now")
    place = args.models_dir
    while not place.exists():
        place = place.parent
    print(f"Disk: {shutil.disk_usage(place).free / 1e9:.0f} GB free in {place}")
    ok = bool(props)
    for tool in ("ffmpeg",):
        if shutil.which(tool) is None:
            print(f"Missing program: {tool}")
            ok = False
    for name in ("triton", "comfy_kitchen", "transformers", "safetensors", "pydantic", "einops", "diffusers"):
        if importlib.util.find_spec(name) is None:
            print(f"Missing Python package: {name}")
            ok = False
    if gone:
        ok = False
        print("Missing files:\n  " + "\n  ".join(gone))
        print("\nDownload (about 130 GB in all; it continues where it stopped):")
        print(f"  python {args.nodes_dir}/download_models.py --quant qtip15 --dir {args.models_dir}")
        print(f"  hf download Alissonerdx/MAGI-2-ComfyUI loras/{DMD2} --local-dir {args.models_dir}")
    else:
        load_backend(args.nodes_dir)
        speed = importlib.import_module("magi2_low_vram_backend.speed").disk_gb_s(found["model"])
        size = model_sizes(found["model"])[0]
        print(f"SSD:  {speed} GB/s. Reading the {size:.0f} GB model once per step takes about {size / speed:.0f} s, "
              f"so {args.steps[0]} steps need at least about {args.steps[0] * size / speed / 60:.0f} min without a RAM cache")
    print("\nReady." if ok else "\nNot ready yet.")
    return 0 if ok else 1


def prepare(args):
    found = files(args)
    gone = missing(found)
    if gone:
        raise SystemExit("Missing files (run `check` for the download commands):\n  " + "\n  ".join(gone))
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA card found")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is missing")
    card = torch.cuda.get_device_properties(0)
    name, real_gb = card.name, card.total_memory / 2**30
    limited = real_gb > args.card_gb + 0.5
    if limited:
        limit_card(args.card_gb)
    pipe, tr = load_backend(args.nodes_dir)
    label = f"{name}, limited to {args.card_gb:g} GB" if limited else f"{name}, {real_gb:.0f} GB"
    if not hasattr(tr, "experts_log"):  # a second model in the same program shares it, instead of counting twice
        tr.experts_log = Experts(tr)
    return found, pipe, tr.experts_log, label


def write_report(out: Path, report: dict, lines: list[str]) -> None:
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(args) -> int:
    out: Path = args.out_dir
    if (out / "report.json").exists():
        raise SystemExit(f"{out} already has a report: choose another --out-dir")
    found, pipe, experts, label = prepare(args)
    out.mkdir(parents=True, exist_ok=True)
    size = f"{args.width}x{args.height}, {args.seconds:g} s"
    head = ["# MAGI-2 on a small card", "", f"Card: {label}  ", f"RAM available at the start: {available_ram_gb():.0f} GB, RAM cache {args.ram_cache_gb:g} GB  ",
            f"Model: {found['model'].name}, DMD2 v3, {size}, seed {args.seed}", "",
            "| Video | Steps | Total | Per step | Peak card memory | Lowest free RAM | Read from SSD |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    settings = {k: getattr(args, k) for k in ("card_gb", "ram_cache_gb", "width", "height", "seconds", "seed")}
    report = {"card": label, "settings": settings, "model": str(found["model"]), "videos": []}
    usage: dict[str, dict] = {}
    # The first prompt with every step count, the others with the first one: enough for times and for the experts.
    jobs = [(p, s) for p in args.prompts for s in (args.steps if p == args.prompts[0] else args.steps[:1])]
    sizes = model_sizes(found["model"])
    for i, (name, steps) in enumerate(jobs, 1):
        print(f"\n===== {i}/{len(jobs)}: {name}, {steps} steps =====", flush=True)
        experts.recording = steps == args.steps[0]
        experts.start()
        row = {"prompt": name, **one_video(args, pipe, found, PROMPTS[name], steps, out / f"{name}_{steps}steps.mp4")}
        report["videos"].append(row)
        if experts.recording and "failed" not in row and experts.weight is not None:
            usage[name] = {"weight": experts.weight, "count": experts.count}
            torch.save({"steps": steps, "layers": experts.moe_layers, "usage": usage}, out / "experts.pt")
        if "failed" in row:
            head.append(f"| {name} | {steps} | **failed**: {row['failed']} | | | | |")
        else:
            per = row["seconds_per_step"]
            v = row["video"]
            head.append(f"| {name} | {steps} | {row['total_seconds'] / 60:.1f} min | {sum(per) / max(1, len(per)):.0f} s | {row['peak_card_gb']:.2f} GB | "
                        f"{min(row[s]['lowest_free_ram_gb'] for s in ('text', 'video', 'decode')):.1f} GB | {v['read_from_disk_gb']:.0f} GB |")
        lines = head + [""]
        if usage:
            more, report["experts"] = expert_report(usage, sizes)
            lines += more
            more, report["themes"] = theme_report(usage)
            lines += more
        write_report(out, report, lines)  # after every video, so that a crash loses nothing
    print("\n" + "\n".join(lines) + f"\n\n[DONE] {out / 'report.md'}", flush=True)
    return 0 if all("failed" not in v for v in report["videos"]) else 1


def cmd_prune(args) -> int:
    out: Path = args.out_dir
    if not (out / "experts.pt").is_file():
        raise SystemExit(f"No experts.pt in {out}: use `run` first")
    saved = torch.load(out / "experts.pt", weights_only=True)
    before = json.loads((out / "report.json").read_text(encoding="utf-8"))
    for k, v in before["settings"].items():  # the same video, apart from the experts
        setattr(args, k, v)
    args.model = Path(before["model"])
    usage, steps = saved["usage"], saved["steps"]
    name = args.prompt or list(usage)[-1]
    if name not in usage:
        raise SystemExit(f"--prompt: `run` made {', '.join(usage)}")
    tuned = [n for n in args.tune_on or usage if n != name]
    if set(tuned) - set(usage):
        raise SystemExit(f"--tune-on: `run` made {', '.join(usage)}")
    others = [usage[n]["weight"] for n in tuned]
    if not others:
        raise SystemExit("`run` made one prompt only. The experts have to be chosen with other prompts than the one that is tested")
    keep = choose(others, args.drop)
    found, pipe, experts, label = prepare(args)
    experts.keep, experts.recording = keep, False
    tag = f"{name}_{steps}steps_without{round(args.drop * 100)}percent" + (f"_{args.label}" if args.label else "")
    row = one_video(args, pipe, found, PROMPTS[name], steps, out / f"{tag}.mp4")
    row.update(prompt=name, drop=args.drop, tuned_on=tuned, lost_percent=lost(usage[name]["weight"], keep))
    (out / f"{tag}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
    if "failed" in row:
        return 1
    side_by_side(out / f"{name}_{steps}steps.mp4", out / f"{tag}.mp4", out / f"{tag}_side_by_side.mp4")
    print(f"\nLost router weight: {row['lost_percent']}\n[DONE] all experts left, pruned right: {out / f'{tag}_side_by_side.mp4'}", flush=True)
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn in (("check", cmd_check), ("run", cmd_run), ("prune", cmd_prune)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--nodes-dir", type=Path, required=True, help="folder of MAGI-2-ComfyUI")
        p.add_argument("--models-dir", type=Path, required=True, help="folder with diffusion_models, text_encoders, vae, loras")
        p.add_argument("--model", type=Path, help="default: qtip_15_mix_sharded in --models-dir")
        p.add_argument("--lora", type=Path, help="default: DMD2 v3 in --models-dir")
        p.add_argument("--card-gb", type=float, default=8.0)
        if name != "prune":
            p.add_argument("--steps", type=int, nargs="+", default=[6, 8])
        if name != "check":
            p.add_argument("--out-dir", type=Path, default=Path("low_vram_out"))
        if name == "run":
            p.add_argument("--ram-cache-gb", type=float, default=8.0, help="8 is the upstream advice for a PC with 32 GB")
            p.add_argument("--width", type=int, default=640)
            p.add_argument("--height", type=int, default=352)
            p.add_argument("--seconds", type=float, default=5.0)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--prompts", nargs="+", choices=list(PROMPTS), default=["portrait", "talking", "dog", "street"])
        if name == "prune":
            p.add_argument("--drop", type=float, default=0.25, help="part of the experts to remove")
            p.add_argument("--tune-on", nargs="+", choices=list(PROMPTS), help="choose the experts with these videos of `run`. Default: all others")
            p.add_argument("--label", default="", help="added to the file name")
            p.add_argument("--prompt", choices=list(PROMPTS), help="default: the last one of `run`")
    args = ap.parse_args(argv)
    args.nodes_dir, args.models_dir = args.nodes_dir.expanduser().resolve(), args.models_dir.expanduser().resolve()
    return args


if __name__ == "__main__":
    parsed = parse_args()
    raise SystemExit(parsed.fn(parsed))
