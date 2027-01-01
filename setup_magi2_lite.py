#!/usr/bin/env python3
"""One command to run the smaller MAGI-2 in ComfyUI: nodes, model, decoders and turbo LoRA.

    python setup_magi2_lite.py

Run it again at any time: it goes on where it stopped and skips what is there.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = "https://github.com/alisson-anjos/MAGI-2-ComfyUI"
NODES_VERSION = "69c2208a916ececb80ab085f5530f645c10044ae"  # the version that we tested: it changes many times a day, and our node changes parts of it
NAME, ORIGINAL = "magi2_lite25", "qtip_15_mix_sharded"
RECIPE = HERE / "vmcompressor" / "recipes" / f"{NAME}.pt"
WORKFLOW = "magi2_lite25_t2v_8step"
MODEL_GB, SUPPORT_GB = 87, 22


def stop(text: str) -> None:
    raise SystemExit(f"\nSTOPPED: {text}")


def is_comfy(folder: Path) -> bool:
    return (folder / "custom_nodes").is_dir() and ((folder / "main.py").is_file() or (folder / "models").is_dir())


def find_comfy(given: Path | None) -> Path:
    if given:
        given = given.expanduser().resolve()
        for folder in (given, given / "ComfyUI"):
            if is_comfy(folder):
                return folder
        stop(f"{given} is not a ComfyUI folder: it has no custom_nodes folder.")
    home, here = Path.home(), Path.cwd()
    for folder in (*HERE.parents, here, *here.parents, here / "ComfyUI", home / "ComfyUI", home / "Documents" / "ComfyUI"):
        if is_comfy(folder):
            return folder
    stop("I could not find ComfyUI. Say where it is:\n  python setup_magi2_lite.py --comfy /path/to/ComfyUI")


def find_python(comfy: Path) -> str:
    """The Python that ComfyUI uses. The one of the system is often another one, and then nothing works."""
    places = [comfy.parent / "python_embeded" / "python.exe"]
    for venv in (comfy / ".venv", comfy / "venv", comfy.parent / "venv", comfy.parent / ".venv"):
        places += [venv / "Scripts" / "python.exe", venv / "bin" / "python"]
    for python in [*(str(p) for p in places if p.is_file()), sys.executable]:
        if subprocess.run([python, "-c", "import torch"], capture_output=True).returncode == 0:
            return python
    stop("I could not find the Python that ComfyUI uses. Start this script with it:\n  /path/to/python setup_magi2_lite.py")


def find_pack(comfy: Path, name: str) -> Path | None:
    return next((p for p in (comfy / "custom_nodes").iterdir() if p.is_dir() and p.name.lower() == name.lower()), None)


def install_nodes(comfy: Path) -> None:
    pack = find_pack(comfy, "MAGI-2-ComfyUI")
    if pack is None:
        print("Installing MAGI-2-ComfyUI by Alissonerdx ...", flush=True)
        pack = comfy / "custom_nodes" / "MAGI-2-ComfyUI"
        with urllib.request.urlopen(f"{NODES}/archive/{NODES_VERSION}.zip", timeout=120) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(comfy / "custom_nodes")
        (comfy / "custom_nodes" / f"MAGI-2-ComfyUI-{NODES_VERSION}").rename(pack)
    print("Installing what the nodes need ...", flush=True)
    if subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(pack / "requirements.txt")]).returncode:
        stop(f"pip failed, see above. Install {pack / 'requirements.txt'} with ComfyUI's Python, then run this again.")
    install_our_node(comfy)


def install_our_node(comfy: Path) -> None:
    """If this repo is not in custom_nodes, copy what ComfyUI needs to it."""
    if HERE.parent == comfy / "custom_nodes":
        return
    ours = comfy / "custom_nodes" / "Video-Model-Compressor"
    for part in ("vmcompressor", "example_workflows", "licenses"):
        shutil.copytree(HERE / part, ours / part, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for file in ("__init__.py", "LICENSE", "NOTICE"):
        shutil.copy2(HERE / file, ours)


def free_gb(folder: Path) -> float:
    """Free space where ``folder`` is, or will be."""
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free / 1e9


def build_model(original: Path, out: Path) -> None:
    """Make the smaller model from the original on this disk, which saves a download of 87 GB. The original is not changed."""
    import torch

    from vmcompressor.models.magi2 import Magi2

    keep = torch.load(RECIPE, weights_only=True)
    note = {"modified_with": "Video Model Compressor", "modification": f"{1 - float(keep.double().mean()):.1%} of the experts removed, other weights unchanged"}
    Magi2.export({"checkpoint": str(original), "models_dir": ""}, keep, out, note)


def is_older(out: Path) -> bool:
    """Was the smaller model made from an earlier list of experts than the one in this repo?"""
    import torch

    record = out / "vmcompressor.json"
    if not record.is_file():
        return False
    made = json.loads(record.read_text(encoding="utf-8")).get("expert_numbers", {})
    now = [k.flatten().nonzero().flatten().tolist() for k in torch.load(RECIPE, weights_only=True)]
    return bool(made) and list(made.values()) != now


def main() -> None:
    ap = argparse.ArgumentParser(description="Install the smaller MAGI-2 for ComfyUI: nodes, model, decoders and turbo LoRA.")
    ap.add_argument("--comfy", type=Path, help="ComfyUI folder (default: found automatically)")
    ap.add_argument("--models", type=Path, help="another folder for the models, for example on a faster SSD")
    ap.add_argument("--yes", action="store_true", help="do not ask before the download")
    a = ap.parse_args()

    comfy = find_comfy(a.comfy)
    python = find_python(comfy)
    if Path(python).absolute() != Path(sys.executable).absolute():
        extra = [x for k, v in (("--comfy", comfy), ("--models", a.models and a.models.expanduser().resolve())) if v for x in (k, str(v))]
        raise SystemExit(subprocess.run([python, str(HERE / "setup_magi2_lite.py"), *extra, *(["--yes"] if a.yes else [])]).returncode)

    models = (a.models.expanduser() if a.models else comfy / "models").resolve()
    out = models / "diffusion_models" / NAME
    original = models / "diffusion_models" / ORIGINAL
    build = (original / "model.safetensors.index.json").is_file()
    have = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9 if out.is_dir() else 0
    has_text = (models / "text_encoders" / "qwen3.5_27b_w4a8_int.safetensors").is_file()
    model, support = max(0, MODEL_GB - round(have)), SUPPORT_GB * (not has_text)
    need, download = model + support, support if build else model + support
    free = free_gb(models)
    print(f"ComfyUI: {comfy}\nPython:  {python}\nModels:  {models}\nDisk:    about {need:.0f} GB needed, {free:.0f} GB free")
    if free < need:
        stop(f"Not enough space. Free {need - free:.0f} GB, or use another disk:\n  python setup_magi2_lite.py --models /path/on/another/disk")
    question = f"Download up to {download:.0f} GB." if download else "Make the smaller model from the original that you have."
    if need and not a.yes and input(f"{question} Start? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        stop("Nothing was changed.")

    print("\n[1/3] Nodes", flush=True)
    install_nodes(comfy)
    print("\n[2/3] Model, text encoder, decoders and turbo LoRA", flush=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    models.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(HERE / "scripts" / "download_turbo.py"), str(models), *(["--no-model"] if build else [])]
    if subprocess.run(command).returncode:
        stop("The download broke off, see above. Run the same command again: it goes on where it was.")
    print("\n[3/3] Last checks", flush=True)
    if a.models:
        tell_comfy(comfy, models)
    if build and not (out / "model.safetensors.index.json").is_file():
        print("Making the smaller model from the original that you already have. The original is not changed.", flush=True)
        sys.path.insert(0, str(HERE))
        build_model(original, out)
    elif build and is_older(out):
        print(f"\nYour smaller model was made with an older list of experts. For the new one, delete this folder and run this again:\n  {out}")
    where = "Workflow > Browse Templates > " + (HERE.name if HERE.parent == comfy / "custom_nodes" else "Video-Model-Compressor")
    print(f"\nREADY. Two steps left:\n  1. Restart ComfyUI.\n  2. Open {WORKFLOW} in {where}, and press Run.")


def tell_comfy(comfy: Path, models: Path) -> None:
    config = comfy / "extra_model_paths.yaml"
    old = config.read_text("utf-8") if config.is_file() else ""
    if not re.search(rf"""^\s*base_path:\s*["']?{re.escape(models.as_posix())}/?["']?\s*$""", old, re.M):
        entry = f"magi2_lite_{n}" if (n := len(re.findall(r"^magi2_lite(?:_\d+)?:", old, re.M))) else "magi2_lite"  # a name can be there only once
        folders = "".join(f"    {n}: {n}\n" for n in ("diffusion_models", "text_encoders", "vae", "vae_approx", "loras"))
        config.write_text(old + ("\n" if old and not old.endswith("\n") else "") + f'{entry}:\n    base_path: "{models.as_posix()}"\n{folders}', encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop("Run the same command again to go on.")
