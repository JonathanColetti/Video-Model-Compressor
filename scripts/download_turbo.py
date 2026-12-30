"""Download what the smaller MAGI-2 needs besides the model itself: text encoder, decoders and turbo LoRA (about 22 GB).

    python scripts/download_turbo.py path/to/ComfyUI/models

`setup_magi2_lite.py` runs this for you. Files that are there already are skipped.
"""
import sys
from pathlib import Path

ALISSONERDX = "Alissonerdx/MAGI-2-ComfyUI"
PARTS = [  # what it is, repo on Hugging Face, files, folder inside models
    ("Text encoder, 18 GB", ALISSONERDX, ["qwen3.5_27b_w4a8_int.safetensors"], "text_encoders"),
    ("Tokenizer", "Qwen/Qwen3.5-27B", ["*.json", "*.txt", "*.jinja"], "text_encoders/Qwen3.5-27B"),
    ("Video decoder, 0.4 GB", "sand-ai/MAGI-2-TurboVAED", ["*"], "vae/turbo_vae"),
    ("Video encoder for start images, 2.8 GB", "Wan-AI/Wan2.2-TI2V-5B", ["Wan2.2_VAE.pth"], "vae"),
    ("Sound decoder, 0.6 GB", "earlab/EAR_VAE", ["pretrained_weight/ear_vae_44k.pyt", "*.json"], "vae/ear_vae"),
    ("Sound statistics", ALISSONERDX, ["audio_latent_stats.safetensors"], "diffusion_models"),
    ("Preview decoder", "lightx2v/Autoencoders", ["lighttaew2_2_v2.safetensors"], "vae_approx"),
    ("Turbo LoRA, 0.1 GB", ALISSONERDX, ["loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"], "."),
]


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        raise SystemExit(__doc__)
    sys.modules["brotli"] = None  # an old brotli package breaks the download of small text files; without it all is well
    from huggingface_hub import snapshot_download

    models = Path(sys.argv[1]).expanduser().resolve()
    for i, (what, repo, files, folder) in enumerate(PARTS, 1):
        print(f"[{i}/{len(PARTS)}] {what}", flush=True)
        snapshot_download(repo, allow_patterns=files, ignore_patterns=["*.index.json"], local_dir=models / folder)


if __name__ == "__main__":
    main()
