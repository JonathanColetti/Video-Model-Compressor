#!/usr/bin/env python3
"""One-command downloader for MAGI-2 ComfyUI Turbo.

Pulls verified quantized base weights, DMD2 Turbo LoRA(s), Qwen3.5-27B W4A8 text encoder,
tokenizer JSONs, TurboVAED, EAR_VAE, Wan2.2_VAE, and preview decoder directly from their
official upstream Hugging Face repositories into standard ComfyUI folders.

Not Apache 2.0: parts are from MAGI-2-ComfyUI by Alissonerdx, see ../NOTICE.

Uses ``local_dir`` downloads (real files, no HF cache symlink traps) and respects
``extra_model_paths.yaml`` when ``--dir`` points to another NVMe SSD.
"""

from __future__ import annotations

import argparse
from pathlib import Path

MAIN_REPO = "Alissonerdx/MAGI-2-ComfyUI"
QWEN_REPO = "Qwen/Qwen3.5-27B"
TURBO_VAE_REPO = "sand-ai/MAGI-2-TurboVAED"
EAR_VAE_REPO = "earlab/EAR_VAE"
WAN_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
PREVIEW_REPO = "lightx2v/Autoencoders"

LORA_FILES = {
    "v3": {
        "filename": "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors",
        "label": "MAGI-2 DMD2 v3 Turbo LoRA g0042 (108 MB, recommended)",
    },
    "v4": {
        "filename": "loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors",
        "label": "MAGI-2 DMD2 v4 Turbo LoRA g0120 (230 MB, experimental)",
    },
}

FOLDERS = ("diffusion_models", "text_encoders", "vae", "vae_approx", "loras")


def _default_models_root() -> Path:
    here = Path(__file__).resolve().parents[1]  # the repo
    if here.parent.name == "custom_nodes":
        return here.parent.parent / "models"
    return Path.cwd() / "models"


def _build_lora_plan(base: Path, lora: str) -> list[dict]:
    if lora == "none":
        return []
    keys = ["v3", "v4"] if lora == "both" else [lora]
    # Upstream stores files under loras/<name>.safetensors; local_dir=base puts them in <base>/loras/
    return [
        {
            "kind": "file",
            "label": LORA_FILES[k]["label"],
            "repo_id": MAIN_REPO,
            "filename": LORA_FILES[k]["filename"],
            "local_dir": base,
        }
        for k in keys
    ]


def _build_plan(
    base: Path,
    quant: str,
    fmt: str,
    lora: str,
    non_moe: str,
    skip_te: bool,
    skip_aux: bool,
    skip_preview: bool,
    lora_only: bool,
) -> list[dict]:
    if lora_only:
        return _build_lora_plan(base, lora if lora != "none" else "v3")

    diff_dir = base / "diffusion_models"
    te_dir = base / "text_encoders"
    tok_dir = te_dir / "Qwen3.5-27B"
    vae_dir = base / "vae"
    approx_dir = base / "vae_approx"

    if quant == "qtip":
        quant = "qtip2"

    plan: list[dict] = []

    if quant == "qtip2":
        if fmt == "sharded":
            plan.append({
                "kind": "snapshot",
                "label": "MAGI-2 QTIP 2-bit sharded (38 shards + index, ~128 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["qtip_2bit_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "file",
                "label": "MAGI-2 QTIP 2-bit single file (127.84 GiB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_qtip_2bit.safetensors",
                "local_dir": diff_dir,
            })
    elif quant == "qtip15":
        if fmt == "sharded":
            plan.append({
                "kind": "snapshot",
                "label": "MAGI-2 QTIP-1.5-Mix sharded (41 shards + index, ~105 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["qtip_15_mix_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "file",
                "label": "MAGI-2 QTIP-1.5-Mix single file (105.34 GiB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_qtip_15_mix.safetensors",
                "local_dir": diff_dir,
            })
    elif quant == "w4a8":
        if fmt == "sharded":
            plan.append({
                "kind": "snapshot",
                "label": "MAGI-2 W4A8 sharded (41 shards + index, ~256 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["w4a8_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "file",
                "label": "MAGI-2 W4A8 single file (256.09 GiB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_w4a8_int.safetensors",
                "local_dir": diff_dir,
            })
    elif quant == "lf-ternary":
        if fmt == "single":
            raise SystemExit("Ternary (lf-ternary) is only available in sharded format.")
        nm = "w6a8" if non_moe == "auto" else non_moe
        plan.extend([
            {
                "kind": "file",
                "label": f"LatentFlow non-MoE backbone ({nm.upper()})",
                "repo_id": MAIN_REPO,
                "filename": f"lf_progressive/magi2_lf_non_moe_{nm}.safetensors",
                "local_dir": diff_dir,
            },
            {
                "kind": "snapshot",
                "label": "LatentFlow Ternary 1.60 bpw MoE experts (36 shards, ~94 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["lf_progressive/lf_experts_ternary_sharded/**"],
                "local_dir": diff_dir,
            },
        ])

    plan.append({
        "kind": "file",
        "label": "Audio latent normalization stats (672 B)",
        "repo_id": MAIN_REPO,
        "filename": "audio_latent_stats.safetensors",
        "local_dir": diff_dir,
    })

    if not skip_te:
        plan.append({
            "kind": "file",
            "label": "Qwen3.5-27B W4A8 text encoder (17.00 GiB)",
            "repo_id": MAIN_REPO,
            "filename": "qwen3.5_27b_w4a8_int.safetensors",
            "local_dir": te_dir,
        })

    if not skip_aux:
        plan.extend([
            {
                "kind": "snapshot",
                "label": "Qwen3.5-27B tokenizer/config JSONs only (no BF16 shards)",
                "repo_id": QWEN_REPO,
                "allow_patterns": ["*.jinja", "*.json", "*.txt", "tokenizer.model"],
                "ignore_patterns": ["*.safetensors", "*.safetensors.index.json", "*.bin"],
                "local_dir": tok_dir,
            },
            {
                "kind": "snapshot",
                "label": "MAGI-2 TurboVAED video decoder (0.4 GiB)",
                "repo_id": TURBO_VAE_REPO,
                "local_dir": vae_dir / "turbo_vae",
            },
            {
                "kind": "snapshot",
                "label": "EAR_VAE 44.1 kHz stereo audio decoder (0.6 GiB)",
                "repo_id": EAR_VAE_REPO,
                "allow_patterns": ["pretrained_weight/ear_vae_44k.pyt", "*.json", "config/**"],
                "local_dir": vae_dir / "ear_vae",
            },
            {
                "kind": "file",
                "label": "Wan2.2_VAE.pth video encoder for I2V/R2V (2.8 GiB)",
                "repo_id": WAN_VAE_REPO,
                "filename": "Wan2.2_VAE.pth",
                "local_dir": vae_dir,
            },
        ])

    if not skip_preview:
        plan.append({
            "kind": "file",
            "label": "lighttaew2_2_v2 moving step preview decoder (44 MB)",
            "repo_id": PREVIEW_REPO,
            "filename": "lighttaew2_2_v2.safetensors",
            "local_dir": approx_dir,
        })

    plan.extend(_build_lora_plan(base, lora))
    return plan


def _maybe_update_extra_paths(folder: Path) -> None:
    here = Path(__file__).resolve().parents[1]  # the repo
    if here.parent.name != "custom_nodes":
        path_str = folder.as_posix()
        entries = "\n".join(f"    {name}: {name}" for name in FOLDERS)
        print(
            "\nAdd this block to your ComfyUI extra_model_paths.yaml if using another SSD:\n\n"
            f"magi2_models:\n    base_path: \"{path_str}\"\n{entries}\n"
        )
        return

    comfy = here.parent.parent
    config = comfy / "extra_model_paths.yaml"
    old = config.read_text(encoding="utf-8") if config.is_file() else ""
    path_str = folder.as_posix()
    body = f"    base_path: \"{path_str}\"\n" + "".join(f"    {name}: {name}\n" for name in FOLDERS)
    if path_str in old:
        return
    name, idx = "magi2_models", 2
    while f"{name}:" in old:
        name, idx = f"magi2_models_{idx}", idx + 1
    block = f"{name}:\n{body}"
    with config.open("a", encoding="utf-8") as fh:
        fh.write(("\n" if old and not old.endswith("\n") else "") + block)
    print(f"Added {folder} to {config}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download MAGI-2 quantized base weights, VAEs, and DMD2 Turbo LoRA(s)."
    )
    ap.add_argument(
        "--quant",
        choices=["qtip2", "qtip", "qtip15", "w4a8", "lf-ternary", "none"],
        default="qtip2",
        help="Base model quant: qtip2 (default, 128 GiB), qtip15 (105 GiB), w4a8 (256 GiB), lf-ternary (115 GiB, no LoRA), none (everything except the base model).",
    )
    ap.add_argument(
        "--format",
        choices=["sharded", "single"],
        default="sharded",
        help="sharded (default, resumable) or single unified .safetensors file (not for lf-ternary).",
    )
    ap.add_argument(
        "--lora",
        choices=["v3", "v4", "both", "none"],
        default="v3",
        help="Turbo DMD2 LoRA: v3 (default, recommended, 108 MB), v4 (experimental, 230 MB), both, or none.",
    )
    ap.add_argument(
        "--non-moe",
        choices=["auto", "bf16", "w6a8"],
        default="auto",
        help="Non-MoE backbone for lf-ternary (default auto -> w6a8).",
    )
    ap.add_argument("--lora-only", action="store_true", help="Download only the Turbo LoRA(s), skipping base/TE/VAEs.")
    ap.add_argument("--dir", type=Path, default=None, help="Target models root (e.g., D:/magi2 on a fast NVMe SSD).")
    ap.add_argument("--skip-text-encoder", action="store_true", help="Skip Qwen3.5-27B W4A8 text encoder.")
    ap.add_argument("--skip-aux", action="store_true", help="Skip tokenizer JSONs, TurboVAED, EAR_VAE, Wan2.2_VAE.pth.")
    ap.add_argument("--skip-preview", action="store_true", help="Skip the 44 MB moving step preview decoder.")
    ap.add_argument("--dry-run", action="store_true", help="Print the download plan without touching the network.")
    args = ap.parse_args()

    if args.quant == "lf-ternary" and args.lora != "none" and not args.lora_only:
        print(
            "[warning] DMD2 LoRAs can cause coloured bands on lf-ternary. "
            "Recommended: --quant lf-ternary --lora none (16 steps)."
        )

    default_root = _default_models_root().resolve()
    base = default_root if args.dir is None else args.dir.expanduser().resolve()
    plan = _build_plan(
        base=base,
        quant=args.quant,
        fmt=args.format,
        lora=args.lora,
        non_moe=args.non_moe,
        skip_te=args.skip_text_encoder,
        skip_aux=args.skip_aux,
        skip_preview=args.skip_preview,
        lora_only=args.lora_only,
    )

    mode = "lora-only" if args.lora_only else f"{args.quant}/{args.format} + lora={args.lora}"
    print(f"MAGI-2 Turbo download plan ({mode}) -> {base}")
    for i, item in enumerate(plan, 1):
        print(f"  [{i}/{len(plan)}] {item['label']}")
        print(f"        repo={item['repo_id']} -> {item['local_dir']}")

    if args.dry_run:
        print("\n[dry-run] No files were downloaded.")
        return 0

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    for i, item in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] Downloading: {item['label']} ...", flush=True)
        local_dir = Path(item["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        if item["kind"] == "file":
            hf_hub_download(
                repo_id=item["repo_id"],
                filename=item["filename"],
                local_dir=str(local_dir),
            )
        else:
            kwargs = {
                "repo_id": item["repo_id"],
                "local_dir": str(local_dir),
            }
            if "allow_patterns" in item:
                kwargs["allow_patterns"] = item["allow_patterns"]
            if "ignore_patterns" in item:
                kwargs["ignore_patterns"] = item["ignore_patterns"]
            snapshot_download(**kwargs)

    if base != default_root and not args.lora_only:
        _maybe_update_extra_paths(base)

    print("\nDone! Restart ComfyUI and load a workflow from example_workflows/.")
    if args.lora in ("v3", "both") or args.lora_only:
        print("Turbo settings: steps=6 (or 8 for QTIP-1.5-Mix/detail), strength=1.0, skip_layers=auto, euler, magi2_shifted, video_shift=7.0, audio_shift=3.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
