"""MAGI-2 through MAGI-2-ComfyUI (https://github.com/alisson-anjos/MAGI-2-ComfyUI)."""
from __future__ import annotations

import argparse
import importlib
import json
import re
from pathlib import Path

from vmcompressor import export
from vmcompressor.comfyui.magi2 import FULL, HEADS, experts_per_layer, support
from vmcompressor.models.base import Model

EXPERT = re.compile(r"block\.layers\.(\d+)\.mlp\.moe_mlp\.(router\.weight|router\.expert_bias|W_(?:gate_up|down)\.(?:weight|weight_s_channel|weight_s_rel|comfy_quant))$")
LAYERS = range(2, 38)  # the layers with experts in the full model


class Magi2(Model):
    kinds = ("video", "audio", "text")
    outputs = ("video", "sound")
    active = 8
    options = {"nodes_dir": None, "models_dir": None, "checkpoint": "", "lora": "", "card_gb": 8.0, "ram_cache_gb": 8.0,
               "width": 640, "height": 352, "seconds": 5.0}

    def __init__(self, **options) -> None:
        super().__init__(**options)
        from vmcompressor.models import magi2_backend as backend

        paths = {k: Path(options[k]).expanduser().resolve() if options[k] else None for k in ("nodes_dir", "models_dir", "checkpoint", "lora")}
        self.backend, self.args = backend, argparse.Namespace(**{**options, **paths}, model=paths["checkpoint"])
        self.found, self.pipe, self.experts, self.card = backend.prepare(self.args)
        support(self.pipe)
        self.full = set(experts_per_layer(self.found["model"]).values()) == {FULL}  # the usage tensor needs the same number in every layer

    def generate(self, prompt, seed, steps, path, keep):
        self.args.seed = seed
        self.experts.keep, self.experts.recording = keep, self.full and keep is None
        self.experts.start()
        row = self.backend.one_video(self.args, self.pipe, self.found, prompt, steps, path)
        return dict(row, card=self.card), self.experts.weight

    def drift(self, prompt, seed, steps, at, keeps):
        a, found, experts, pipe = self.args, self.found, self.experts, self.pipe
        native = a.nodes_dir / "backend" / "native"
        Sequence = importlib.import_module(pipe.__package__ + ".native.sequence").Sequence
        errors, original, step = [[0.0] * len(self.outputs) for _ in keeps], Sequence.forward, [0]

        def forward(seq, *args, **kw):
            """After the full model's answer, every cut answers the same input. The video goes on with the full model."""
            full = original(seq, *args, **kw)
            if step[0] in at:
                for i, keep in enumerate(keeps):
                    experts.keep = keep
                    cut = original(seq, *args, **kw)
                    for j, (c, f) in enumerate(zip(cut, full, strict=True)):
                        errors[i][j] += float((c.float() - f.float()).norm() / f.float().norm().clamp_min(1e-12)) / len(at)
                experts.keep = None
            step[0] += 1
            return full

        recording, experts.keep, experts.recording, Sequence.forward = experts.recording, None, False, forward
        try:
            cond = pipe.encode_text(found["text encoder"], prompt, native, tokenizer_override=str(found["tokenizer"]))
            bundle = {"model_path": found["model"], "code_dir": native, "swap": pipe.SwapConfig(vram_preset="Auto (Detect GPU)", ram_cache_gb=a.ram_cache_gb),
                      "loras": [{"path": found["turbo LoRA"], "strength": 1.0, "skip_layers": "auto"}]}
            pipe.sample_latents(bundle, cond, a.width, a.height, a.seconds, 12.5, steps, 8, seed)
        finally:
            Sequence.forward, experts.keep, experts.recording = original, None, recording
        if step[0] != steps:
            raise RuntimeError(f"expected {steps} steps and saw {step[0]}: this version of MAGI-2-ComfyUI samples in another way")
        return errors

    @classmethod
    def export(cls, options, keep, out, note, bits=0, *, fetch=None):
        if bits:
            raise ValueError("The QTIP version of MAGI-2 is already compressed: leave out --bits")
        src = Path(options["checkpoint"] or Path(options["models_dir"]) / "diffusion_models" / "qtip_15_mix_sharded").expanduser().resolve()
        sizes = dict.fromkeys(LAYERS, FULL) if fetch else experts_per_layer(src)
        if len(sizes) != keep.shape[0] or set(sizes.values()) != {keep.shape[-1]} or keep.shape[1] != HEADS:
            raise ValueError(f"The cut is for {keep.shape[0]} layers with {keep.shape[-1]} experts per head, and {src} is different")
        rows = {layer: keep[i].flatten().nonzero().flatten().tolist() for i, layer in enumerate(sizes)}

        def rows_of(name: str) -> list[int] | None:
            found = EXPERT.match(name)
            if not found and ".moe_mlp." in name and not name.endswith("weight_codebook_qtip"):
                raise ValueError(f"{name}: this kind of checkpoint is not supported yet, only QTIP")
            return rows[int(found[1])] if found and not found[2].endswith("comfy_quant") else None

        def replace(shard: Path) -> dict[str, bytes]:
            """The description of the format also holds the number of experts."""
            new = {}
            for name in export.read_header(shard)[0]:
                found = EXPERT.match(name)
                if found and found[2].endswith("comfy_quant"):
                    new[name] = json.dumps({**json.loads(export.read_bytes(shard, name)), "num_experts": len(rows[int(found[1])])}).encode()
            return new

        about = {"kept": float(keep.double().mean()), "experts_per_layer": {str(k): len(v) // HEADS for k, v in rows.items()},
                 "expert_numbers": {str(k): v for k, v in rows.items()}, **note}
        return export.write_checkpoint(src, Path(out), rows_of, replace, note, about, fetch)
