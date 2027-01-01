#!/usr/bin/env python3
"""One command to run the smaller LingBot-Video in ComfyUI: model, text encoder, decoder and the code it needs.

    python setup_lingbot.py

Run it again at any time: it goes on where it stopped and skips what is there.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from setup_magi2_lite import HERE, find_comfy, find_python, stop

CODE = "https://github.com/Robbyant/lingbot-video/archive/{}.zip"
CODE_VERSION = "dd5c231e793406c6a8893e9e4307008a9c2adfe4"
ORIGINAL, ORIGINAL_VERSION = "robbyant/lingbot-video-moe-dmd-30b-a3b", "3541a488761a6ce7a19456c3cbf881319565dea6"
SMALL = "JonathanColetti/LingBot-Video-MoE-DMD-Small"
NEEDS = ["accelerate>=1.8", "diffusers>=0.39", "transformers>=5.0,<6", "huggingface_hub", "safetensors", "scipy"]
WORKFLOW = "lingbot_small_t2v"
SIZE_GB = 18


def install_code(folder: Path) -> None:
    if (folder / "lingbot_video" / "__init__.py").is_file():
        return
    with urllib.request.urlopen(CODE.format(CODE_VERSION), timeout=120) as r:
        files = zipfile.ZipFile(io.BytesIO(r.read()))
    new = folder.with_name(folder.name + ".part")
    shutil.rmtree(new, ignore_errors=True)
    for name in files.namelist():
        inside = name.split("/", 1)[1]
        if not name.endswith("/") and (inside.startswith("lingbot_video/") or inside == "LICENSE"):
            (new / inside).parent.mkdir(parents=True, exist_ok=True)
            (new / inside).write_bytes(files.read(name))
    new.rename(folder)


def install_node(comfy: Path) -> None:
    if HERE.parent == comfy / "custom_nodes":
        return
    ours = comfy / "custom_nodes" / "Video-Model-Compressor"
    for part in ("vmcompressor", "example_workflows"):
        shutil.copytree(HERE / part, ours / part, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(HERE / "__init__.py", ours)


def main() -> None:
    ap = argparse.ArgumentParser(description="Install the smaller LingBot-Video for ComfyUI.")
    ap.add_argument("--comfy", type=Path, help="ComfyUI folder (default: found automatically)")
    ap.add_argument("--yes", action="store_true", help="do not ask before the download")
    a = ap.parse_args()
    comfy = find_comfy(a.comfy)
    python = find_python(comfy)
    if Path(python).absolute() != Path(sys.executable).absolute():
        raise SystemExit(subprocess.run([python, str(HERE / "setup_lingbot.py"), "--comfy", str(comfy), *(["--yes"] if a.yes else [])]).returncode)

    out = comfy / "models" / "lingbot_video"
    out.mkdir(parents=True, exist_ok=True)
    have = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    need, free = max(0.0, SIZE_GB - have), shutil.disk_usage(out).free / 1e9
    print(f"ComfyUI: {comfy}\nPython:  {python}\nDisk:    about {need:.0f} GB needed, {free:.0f} GB free")
    if free < need:
        stop(f"Not enough space. Free {need - free:.0f} GB, then run this again.")
    if need >= 1 and not a.yes and input(f"Download about {need:.0f} GB. Start? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        stop("Nothing was changed.")

    print("\n[1/3] What the node needs", flush=True)
    if subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *NEEDS]).returncode:
        stop("pip failed, see above.")
    print("\n[2/3] Model, text encoder and decoder", flush=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(ORIGINAL, revision=ORIGINAL_VERSION, local_dir=out, allow_patterns=["text_encoder/*", "vae/*", "processor/*"])
        snapshot_download(SMALL, local_dir=out, allow_patterns=["transformer/*", "LICENSE"])
        install_code(out / "code")
    except OSError as e:
        stop(f"The download broke off: {e}\nRun the same command again: it goes on where it was.")
    print("\n[3/3] Node and workflow", flush=True)
    install_node(comfy)
    where = HERE.name if HERE.parent == comfy / "custom_nodes" else "Video-Model-Compressor"
    print(f"\nREADY. Two steps left:\n  1. Restart ComfyUI.\n  2. Open {WORKFLOW} in Workflow > Browse Templates > {where}, and press Run.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop("Run the same command again to go on.")
