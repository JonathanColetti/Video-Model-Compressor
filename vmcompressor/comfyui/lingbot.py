"""ComfyUI node that makes videos with the smaller LingBot-Video. The model code is by Robbyant.

Install: run setup_lingbot.py.
"""
from __future__ import annotations

import gc
from pathlib import Path

FOLDER = "lingbot_video"  # in ComfyUI's models folder
CODE = "code"  # in FOLDER: https://github.com/Robbyant/lingbot-video
SIZES = {"832x480": (832, 480), "480x832": (480, 832), "640x384": (640, 384), "480x272": (480, 272)}
STEPS = 8  # the model was trained for exactly 8


def model_folder() -> Path:
    import folder_paths  # ComfyUI's own

    places = [Path(folder_paths.models_dir) / FOLDER, *(Path(p) for p in folder_paths.folder_names_and_paths.get(FOLDER, ([],))[0])]
    for place in places:
        if (place / "transformer" / "vmcompressor.json").is_file():
            return place
    raise RuntimeError("LingBot-Video is not installed. Run setup_lingbot.py, then restart ComfyUI.")


class LingBotTextToVideo:
    CATEGORY = "LingBot-Video"
    DESCRIPTION = "Makes a video without sound. The model needs a long description: this node can write it from your idea."
    FUNCTION = "make"
    RETURN_TYPES, RETURN_NAMES = ("IMAGE", "FLOAT", "STRING"), ("images", "fps", "description")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Who or what is there, the place, the light and what happens."}),
            "size": (list(SIZES),),
            "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 5.0, "step": 0.5}),
            "write_details": ("BOOLEAN", {"default": True, "tooltip": "Turn your idea into the long description that the model was trained on. Switch it off if you wrote a long description yourself."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
        }}

    def make(self, prompt: str, size: str, seconds: float, write_details: bool, seed: int):
        import comfy.model_management as comfy
        import torch
        from comfy.utils import ProgressBar

        from vmcompressor.models.lingbot import FPS, LingBot

        if not prompt.strip():
            raise ValueError("Write a prompt first")
        folder, (width, height) = model_folder(), SIZES[size]
        comfy.unload_all_models()
        comfy.soft_empty_cache()
        free = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0.0
        model = LingBot(code_dir=folder / CODE, model_dir=folder, checkpoint="", card_gb=free, width=width, height=height, seconds=seconds)
        blocks = model.runner.model.blocks
        bar = ProgressBar(STEPS * len(blocks))

        def before_layer(*_):
            comfy.throw_exception_if_processing_interrupted()
            bar.update(1)

        for block in blocks:
            block.register_forward_pre_hook(before_layer)
        try:
            if write_details and not prompt.lstrip().startswith("{"):
                prompt = model.describe(prompt)
            with torch.no_grad():
                images = torch.from_numpy(model._frames(model._latents(prompt, seed, STEPS)).copy())
        except torch.OutOfMemoryError as e:
            raise RuntimeError("This video is too large for your graphics card. Choose a smaller size or fewer seconds, and close other programs that use the card.") from e
        finally:
            del model, blocks
            gc.collect()
            comfy.soft_empty_cache()
        return images, float(FPS), prompt
