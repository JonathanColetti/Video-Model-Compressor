"""Download the smaller MAGI-2 (87 GB) and what it needs: text encoder, decoders and turbo LoRA (about 22 GB).

    python scripts/download_turbo.py path/to/ComfyUI/models

`setup_magi2_lite.py` runs this for you. Files that are there already are skipped.
"""
import sys
from pathlib import Path

OURS = "JonathanColetti/MAGI-2-ComfyUI-Turbo"
ALISSONERDX = "Alissonerdx/MAGI-2-ComfyUI"
TESTED = {  # so that a renamed file there does not break the install. Ours is not here: an update of our model should arrive
    ALISSONERDX: "8a499cda63c003a782c48287292cad1f065aaeda",
    "Qwen/Qwen3.5-27B": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
    "sand-ai/MAGI-2-TurboVAED": "e71461270f40d2d3f0105961213ba959e06d668b",
    "Wan-AI/Wan2.2-TI2V-5B": "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
    "earlab/EAR_VAE": "5950873f1bca6d105fb873af8b68f43b05380093",
    "lightx2v/Autoencoders": "043793f3b3a2ea8db7d0ed8b5a0e8134436d529b",
}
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
MODEL = ("The smaller MAGI-2, 87 GB", OURS, ["diffusion_models/magi2_lite25/*"], ".")


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--no-model"]
    if len(args) != 1 or args[0].startswith("-"):
        raise SystemExit(__doc__)
    sys.modules["brotli"] = None  # an old brotli package breaks the download of small text files; without it all is well
    from huggingface_hub import snapshot_download

    models = Path(args[0]).expanduser().resolve()
    parts = PARTS + [MODEL] * ("--no-model" not in sys.argv)
    for i, part in enumerate(parts, 1):
        what, repo, files, folder = part
        print(f"[{i}/{len(parts)}] {what}", flush=True)
        ignore = None if part is MODEL else ["*.index.json"]
        snapshot_download(repo, revision=TESTED.get(repo), allow_patterns=files, ignore_patterns=ignore, local_dir=models / folder)


if __name__ == "__main__":
    main()
