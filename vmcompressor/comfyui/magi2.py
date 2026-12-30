"""ComfyUI node that loads a smaller MAGI-2. Needs MAGI-2-ComfyUI by Alissonerdx, which does all the real work.

Install: run setup_magi2_lite.py.
"""
from __future__ import annotations

import functools
import importlib
import json
import re
import struct
from pathlib import Path

from vmcompressor.comfyui.base import LoadSmaller

HEADS = 16
FULL = 256  # experts per head that MAGI-2-ComfyUI expects
BIAS = re.compile(r"block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias$")


def experts_per_layer(folder: str | Path) -> dict[int, int]:
    """{layer: experts per head} as they are in the checkpoint. Reads only the headers."""
    folder = Path(folder)
    weights = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    out = {}
    for name, shard in weights.items():
        if found := BIAS.match(name):
            with open(folder / shard, "rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            out[int(found[1])] = header[name]["shape"][0] // HEADS
    return dict(sorted(out.items()))


def fit(model, sizes: dict[int, int]) -> None:
    """Give the empty model as many experts per layer as the checkpoint has."""
    import torch

    for layer, n in sizes.items():
        moe = model.block.layers[layer].mlp.moe_mlp
        if moe.num_experts != n:
            old, moe.num_experts = moe.num_experts, n
            for owner, name in ((moe.router, "weight"), (moe.router, "expert_bias"), (moe, "W_gate_up"), (moe, "W_down")):
                x = getattr(owner, name)
                new = torch.empty(x.shape[0] // old * n, *x.shape[1:], dtype=x.dtype, device=x.device)
                setattr(owner, name, torch.nn.Parameter(new) if isinstance(x, torch.nn.Parameter) else new)


def support(pipeline) -> None:
    """Teach MAGI-2-ComfyUI's pipeline other numbers of experts. Full models run exactly as before."""
    if getattr(pipeline.sample_latents, "fits_experts", False):
        return
    transformer = importlib.import_module(pipeline.__package__ + ".native.transformer").Magi2Transformer
    make, sample, sizes = transformer.__init__, pipeline.sample_latents, {}

    @functools.wraps(make)
    def init(model, *args, **kw):
        make(model, *args, **kw)
        fit(model, sizes)

    @functools.wraps(sample)
    def sample_latents(model_bundle, *args, **kw):
        folder = Path(model_bundle["model_path"])
        sizes.clear()
        if (folder / "vmcompressor.json").is_file():
            sizes.update(experts_per_layer(folder))
        try:
            return sample(model_bundle, *args, **kw)
        finally:
            sizes.clear()

    sample_latents.fits_experts = True
    transformer.__init__, pipeline.sample_latents = init, sample_latents


class LoadSmallerMagi2(LoadSmaller):
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    DESCRIPTION = "Loads a MAGI-2 made smaller by Video Model Compressor. It also loads the full versions."
    uses, settings = "MAGI2LoadModel", ("model", "ram_gb")
    pack, url = "MAGI-2-ComfyUI", "https://github.com/alisson-anjos/MAGI-2-ComfyUI"
    setup = "setup_magi2_lite.py"

    @staticmethod
    def prepare(node) -> None:
        support(importlib.import_module(node.__module__.rsplit(".", 1)[0] + ".backend.pipeline"))
