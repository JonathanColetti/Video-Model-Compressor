"""Benchmark a changed model against the full one, from pairs of videos with the same prompt, seed and steps.

Speed, memory and disk numbers come from the .json next to each video, or from a report.json in the same folder.
The picture numbers only point at videos to look at. They do not replace looking: a person who vanishes is not found by them.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def frames(path: Path, every: int = 4) -> np.ndarray:
    """Every 4th (``every``) picture, [frames, height, width, colour]. Only those are kept in memory."""
    size = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                    "-of", "csv=p=0", str(path)], text=True).strip().split(",")
    w, h = int(size[0]), int(size[1])
    # ffmpeg gives every frame, without options that only new or only old versions of it know
    command = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    kept, n = [], 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as p:
        while len(raw := p.stdout.read(h * w * 3)) == h * w * 3:
            if n % every == 0:
                kept.append(np.frombuffer(raw, np.uint8))
            n += 1
    if p.returncode or not kept:
        raise ValueError(f"{path}: ffmpeg cannot read this video")
    return np.stack(kept).reshape(-1, h, w, 3).astype(np.float32)


def box(x: np.ndarray, k: int) -> np.ndarray:
    for ax in (1, 2):
        s = np.cumsum(np.concatenate([np.zeros_like(x.take([0], ax)), x], ax), ax, dtype=np.float64)
        n = s.shape[ax]
        x = ((s.take(range(k, n), ax) - s.take(range(0, n - k), ax)) / k).astype(np.float32)
    return x


def band(x: np.ndarray) -> float:
    """Strength of the patterns between about 4 and 24 pixels."""
    small, large = box(x, 4), box(x, 24)
    d = 10
    return float(np.sqrt(((small[:, d : d + large.shape[1], d : d + large.shape[2]] - large) ** 2).mean()))


def picture(path: Path) -> dict[str, float]:
    a = frames(path)
    if min(a.shape[1:3]) < 24:
        raise ValueError(f"{path}: the video has to be at least 24 pixels wide and high")
    y = a @ np.array([0.299, 0.587, 0.114], np.float32)
    detail = band(y)
    return {"brightness": float(y.mean()), "detail": detail, "motion": float(np.abs(np.diff(y, axis=0)).mean()),
            "colour_pattern": band(np.stack([a[..., 0] - y, a[..., 2] - y], -1)) / max(detail, 1e-6)}


def measured(path: Path) -> dict:
    own, report = path.with_suffix(".json"), path.parent / "report.json"
    if own.is_file():
        return json.loads(own.read_text(encoding="utf-8"))
    rows = json.loads(report.read_text(encoding="utf-8")).get("videos", []) if report.is_file() else []
    return next((r for r in rows if r.get("file") == path.name), {})


def flags(a: dict, b: dict) -> list[str]:
    out = []
    if b["colour_pattern"] > 1.5 * a["colour_pattern"]:
        out.append("colour patterns")
    if abs(b["brightness"] - a["brightness"]) > 12:
        out.append("brightness")
    if b["detail"] < 0.8 * a["detail"]:
        out.append("less detail")
    if not 0.6 < b["motion"] / max(a["motion"], 1e-6) < 1.6:
        out.append("motion")
    return out


def table(pairs: list[tuple[Path, Path]], extra: dict[str, dict] | None = None, notes: dict[str, list[str]] | None = None) -> str:
    """``extra``: {changed video name: {column: text}}, for example from clip.py. ``notes``: {changed video name: more to look at}."""
    columns = list(dict.fromkeys(c for v in (extra or {}).values() for c in v))
    lines = ["| Video | Time | Card memory, GB | Read from disk, GB | Brightness | Detail | Motion | Colour patterns | " + "".join(c + " | " for c in columns) + "Look at |",
             "|" + " --- |" * (9 + len(columns))]
    for full, changed in pairs:
        a, b, ma, mb = picture(full), picture(changed), measured(full), measured(changed)

        def two(get, form):
            return " → ".join(form.format(x) if x is not None else "?" for x in (get(ma), get(mb)))

        cells = [changed.stem, two(lambda m: m.get("total_seconds"), "{:.0f} s"), two(lambda m: m.get("peak_card_gb"), "{:.1f}"),
                 two(lambda m: m.get("video", {}).get("read_from_disk_gb"), "{:.0f}")]
        cells += [f"{a[k]:{f}} → {b[k]:{f}}" for k, f in (("brightness", ".0f"), ("detail", ".1f"), ("motion", ".1f"), ("colour_pattern", ".2f"))]
        cells += [(extra or {}).get(changed.name, {}).get(c, "?") for c in columns] + [", ".join(flags(a, b) + (notes or {}).get(changed.name, [])) or "-"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
