#!/usr/bin/env python3
"""One command to run the smaller MAGI-2 in ComfyUI: nodes, model, decoders and turbo LoRA.

    python setup_magi2_lite.py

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

HERE = Path(__file__).resolve().parent
NODES = "https://github.com/alisson-anjos/MAGI-2-ComfyUI"
REPO, FOLDER = "Alissonerdx/MAGI-2-ComfyUI", "qtip_15_mix_sharded"
NAME = "magi2_lite25"
RECIPE = HERE / "vmcompressor" / "recipes" / f"{NAME}.pt"
WORKFLOW = "magi2_lite25_t2v_8step"
MODEL_GB, SUPPORT_GB, PIECE_GB = 88, 22, 4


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
    return next((p for p in (comfy / "custom_nodes").iterdir() if p.name.lower() == name.lower()), None)


def install_nodes(comfy: Path) -> None:
    pack = find_pack(comfy, "MAGI-2-ComfyUI")
    if pack is None:
        print("Installing MAGI-2-ComfyUI by Alissonerdx ...", flush=True)
        pack = comfy / "custom_nodes" / "MAGI-2-ComfyUI"
        if shutil.which("git"):
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", NODES, str(pack)], check=True)
        else:
            with urllib.request.urlopen(f"{NODES}/archive/refs/heads/main.zip", timeout=120) as r:
                zipfile.ZipFile(io.BytesIO(r.read())).extractall(comfy / "custom_nodes")
            (comfy / "custom_nodes" / "MAGI-2-ComfyUI-main").rename(pack)
    print("Installing what the nodes need ...", flush=True)
    if subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(pack / "requirements.txt")]).returncode:
        stop(f"pip failed, see above. Install {pack / 'requirements.txt'} with ComfyUI's Python, then run this again.")
    ours = comfy / "custom_nodes" / "vmcompressor_magi2.py"
    if HERE.parent != comfy / "custom_nodes":  # this repo is somewhere else: ComfyUI needs only the node and the workflow
        shutil.copy2(HERE / "vmcompressor" / "comfyui.py", ours)
        saved = comfy / "user" / "default" / "workflows"
        saved.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / "example_workflows" / f"{WORKFLOW}.json", saved)
    elif ours.is_file():
        ours.unlink()  # from an earlier run, the same node twice


def build_model(models: Path) -> None:
    """Download the original in pieces, leave out the experts of the recipe, and delete each piece."""
    out = models / "diffusion_models" / NAME
    if (out / "model.safetensors.index.json").is_file():
        print("The smaller model is there already.")
        return
    import torch
    from huggingface_hub import hf_hub_download

    from vmcompressor.models.magi2 import Magi2

    keep = torch.load(RECIPE, weights_only=True)
    note = {"modified_with": "Video Model Compressor", "modification": f"{1 - float(keep.double().mean()):.1%} of the experts removed, other weights unchanged"}
    whole = models / "diffusion_models" / FOLDER
    if (whole / "model.safetensors.index.json").is_file():
        print("Using the original that you already have. It is not changed.")
        Magi2.export({"checkpoint": str(whole), "models_dir": ""}, keep, out, note)
        return
    pieces = models / "diffusion_models" / f".{NAME}_download"

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(REPO, f"{FOLDER}/{name}", local_dir=pieces))

    source = pieces / FOLDER
    source.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors.index.json", "LICENSE", "NOTICE"):  # not with huggingface_hub: an old brotli package breaks it for text files
        with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/main/{FOLDER}/{name}", timeout=60) as r:
            (source / name).write_bytes(r.read())
    Magi2.export({"checkpoint": str(source), "models_dir": ""}, keep, out, note, fetch)
    shutil.rmtree(pieces)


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
    models.mkdir(parents=True, exist_ok=True)
    have = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9 if out.is_dir() else 0
    has_text = (models / "text_encoders" / "qwen3.5_27b_w4a8_int.safetensors").is_file()
    need = max(0, MODEL_GB + PIECE_GB - have) * (not (out / "model.safetensors.index.json").is_file()) + SUPPORT_GB * (not has_text)
    free = shutil.disk_usage(models).free / 1e9
    print(f"ComfyUI: {comfy}\nPython:  {python}\nModels:  {models}\nDisk:    about {need:.0f} GB needed, {free:.0f} GB free")
    if free < need:
        stop(f"Not enough space. Free {need - free:.0f} GB, or use another disk:\n  python setup_magi2_lite.py --models /path/on/another/disk")
    if need and not a.yes and input("The download can be larger than that, up to 135 GB. Start? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        stop("Nothing was changed.")

    print("\n[1/3] Nodes", flush=True)
    install_nodes(comfy)
    print("\n[2/3] Text encoder, decoders and turbo LoRA", flush=True)
    subprocess.run([sys.executable, str(HERE / "scripts" / "download_turbo.py"), "--quant", "none", *(["--dir", str(models)])], check=True)
    if a.models:
        tell_comfy(comfy, models)
    print("\n[3/3] The smaller model", flush=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    sys.path.insert(0, str(HERE))
    build_model(models)
    where = "Workflow > Browse Templates > " + HERE.name if HERE.parent == comfy / "custom_nodes" else "the Workflows panel"
    print(f"\nREADY. Two steps left:\n  1. Restart ComfyUI.\n  2. Open {WORKFLOW} in {where}, and press Run.")


def tell_comfy(comfy: Path, models: Path) -> None:
    config = comfy / "extra_model_paths.yaml"
    old = config.read_text(encoding="utf-8") if config.is_file() else ""
    if models.as_posix() not in old:
        folders = "".join(f"    {n}: {n}\n" for n in ("diffusion_models", "text_encoders", "vae", "vae_approx", "loras"))
        config.write_text(old + ("\n" if old and not old.endswith("\n") else "") + f'magi2_lite:\n    base_path: "{models.as_posix()}"\n{folders}', encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop("Run the same command again to go on.")
