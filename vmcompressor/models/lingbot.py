"""LingBot-Video MoE, 30B (https://github.com/robbyant/lingbot-video), in the version that needs 8 steps. Makes no sound.

The model code is theirs. This file replaces three parts of it, with the same result, so that it fits on a small card: the
layers visit the card one after the other, the experts work one after the other, and the time signal is stored once
instead of once per token."""
from __future__ import annotations

import gc
import json
import re
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import torch

from vmcompressor import compress
from vmcompressor.export import read_header
from vmcompressor.models.base import Model

INDEX = "diffusion_pytorch_model.safetensors.index.json"
GROUPS = 4  # the router first picks 2 of 4 groups, and then 8 experts in them. So every group loses the same number
EXPERT = re.compile(r"blocks\.(\d+)\.ffn\.(?:experts\.(w[123])|router\.(?:weight|e_score_correction_bias))$")
FPS = 24


class Weights:
    """The tensors of a checkpoint folder, layer by layer."""

    def __init__(self, folder: Path) -> None:
        from safetensors import safe_open

        names = json.loads((folder / INDEX).read_text(encoding="utf-8"))["weight_map"]
        self.files = {f: safe_open(folder / f, "pt") for f in set(names.values())}
        self.layers: dict[int, dict[str, str]] = {}
        self.rest: dict[str, str] = {}
        for name, file in names.items():
            if name.startswith("blocks."):
                _, layer, short = name.split(".", 2)
                self.layers.setdefault(int(layer), {})[short] = file
            else:
                self.rest[name] = file

    def layer(self, i: int) -> dict[str, torch.Tensor]:
        return {short: self.files[file].get_tensor(f"blocks.{i}.{short}") for short, file in self.layers[i].items()}

    def others(self) -> dict[str, torch.Tensor]:
        return {name: self.files[file].get_tensor(name) for name, file in self.rest.items()}


def put(module: torch.nn.Module, name: str, x: torch.Tensor | None) -> None:
    *path, last = name.split(".")
    owner = module.get_submodule(".".join(path))
    if last in owner._buffers:
        owner._buffers[last] = x
    else:
        owner._parameters[last] = None if x is None else torch.nn.Parameter(x, requires_grad=False)


class Runner:
    """Runs their transformer from a folder. ``keep`` [layer, group, expert] switches experts off, ``usage`` counts them."""

    def __init__(self, transformer: torch.nn.Module, weights: Weights, device: str, card_gb: float, amount: float = 1.0) -> None:
        self.model, self.weights, self.device = transformer, weights, device
        self.keep: torch.Tensor | None = None
        self.usage: torch.Tensor | None = None
        self.cuts: list[torch.Tensor] = []  # for `drift`: they answer the same input as the full model, layer by layer
        self.states: list[torch.Tensor] = []
        self.on_card: dict[int, dict[str, torch.Tensor]] = {}
        self.reader, self.next = ThreadPoolExecutor(1), None
        for name, x in weights.others().items():
            put(transformer, name, x.to(device))
        size = sum(x.nbytes for x in weights.layer(0).values()) / 1e9
        # So many layers stay on the card. The others visit it one by one, next to the video itself, of which ``amount`` is the
        # size: 1 is 5 seconds of 832x480. Measured with 2-bit experts: 1.6 GB for an amount of 0.33 and 3.7 GB for 1
        self.stay = max(0, int((card_gb - 0.8 - 3.3 * amount - 2 * size) / size))
        for name in ("time_modulation", "norm_out_modulation"):
            module = getattr(transformer, name)
            module.forward = types.MethodType(self._once(module.forward), module)
        for i, block in enumerate(transformer.blocks):
            block.forward = types.MethodType(self._block(i), block)
            block.ffn.forward = types.MethodType(self._experts(i), block.ffn)
        transformer.patch_embedder.register_forward_hook(lambda _m, _i, out: setattr(self, "n_video", out.shape[1]))
        transformer.norm_out_modulation.register_forward_hook(lambda _m, _i, out: setattr(self, "last", out[:1]))

    @staticmethod
    def _once(forward):
        """Every token gets the same time signal: calculate it for one."""
        return lambda _self, x: forward(x[:1]).expand(x.shape[0], -1)

    def _load(self, i: int) -> dict[str, torch.Tensor]:
        if i in self.on_card:
            return self.on_card[i]
        waiting, self.next = self.next, None
        tensors = waiting[1].result() if waiting and waiting[0] == i else self._read(i)
        out = {k: v.to(self.device, non_blocking=True) for k, v in tensors.items()}
        if i < self.stay:
            self.on_card[i] = out
        after = (i + 1) % len(self.model.blocks)
        if after not in self.on_card and len(self.model.blocks) > 1:
            self.next = after, self.reader.submit(self._read, after)
        return out

    def _read(self, i: int) -> dict[str, torch.Tensor]:
        tensors = self.weights.layer(i)
        return {k: v.pin_memory() for k, v in tensors.items()} if self.device.startswith("cuda") else tensors

    def _block(self, i: int):
        def run(block, x, time6, rotary, mask):
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (time6[:1] + block.scale_shift_table).chunk(6, dim=-1)
            kind = block.attn.to_q.weight.dtype
            out = block.attn((block.norm1(x) * (1 + scale_a) + shift_a).to(kind), rotary, mask)
            x = x + (gate_a.tanh() * block.norm_post_attn(out)).to(x.dtype)
            out = block.ffn((block.norm2(x) * (1 + scale_f) + shift_f).to(kind))
            return x + (gate_f.tanh() * block.norm_post_ffn(out)).to(x.dtype)

        def forward(block, x, time6, rotary, attention_mask=None, moe_padding_mask=None, **_):
            if x.shape[0] != 1 or moe_padding_mask is not None:
                raise NotImplementedError("One video at a time")
            tensors = self._load(i)
            self.expert_weights = {}
            for name, tensor in tensors.items():
                if name.startswith("ffn.experts."):
                    self.expert_weights[name[len("ffn.experts."):]] = tensor
                else:
                    put(block, name, tensor)
            if i == 0:
                self.states = [x] * len(self.cuts)
            keep, usage, self.usage = self.keep, self.usage, None
            try:
                for n, cut in enumerate(self.cuts):
                    self.keep = cut
                    self.states[n] = run(block, self.states[n], time6, rotary, attention_mask)
                self.keep, self.usage = keep, usage
                return run(block, x, time6, rotary, attention_mask)
            finally:  # also when the card is full, so that nothing stays on it
                self.keep, self.usage, self.expert_weights = keep, usage, {}
                for name in tensors:
                    if not name.startswith("ffn.experts."):
                        put(block, name, None)

        return forward

    def _choose(self, i: int, tokens: torch.Tensor, router) -> tuple[torch.Tensor, torch.Tensor]:
        """As in their router. A removed expert can never win, as if it were not there."""
        with torch.autocast(tokens.device.type, enabled=False):
            scores = torch.nn.functional.linear(tokens.float(), router.weight.float()).sigmoid()
        wish = scores + router.e_score_correction_bias
        if self.keep is not None:
            wish = wish.masked_fill(~self.keep[i].to(wish.device).flatten(), float("-inf"))
        grouped = wish.unflatten(-1, (GROUPS, -1))
        groups = grouped.topk(2, dim=-1)[0].sum(-1).topk(router.topk_group, dim=-1)[1]
        allowed = torch.zeros(grouped.shape[:2], dtype=torch.bool, device=wish.device).scatter_(1, groups, True)
        which = grouped.masked_fill(~allowed[..., None], float("-inf")).flatten(1).topk(router.top_k, dim=-1)[1]
        weight = scores.gather(1, which)
        return which, weight / (weight.sum(-1, keepdim=True) + 1e-20) * router.route_scale

    def _experts(self, i: int):
        def forward(ffn, x, padding_mask=None):
            tokens, w = x.flatten(0, 1), self.expert_weights
            which, weight = self._choose(i, tokens, ffn.router)
            n = ffn.router.weight.shape[0]
            if self.usage is not None:
                for kind, part in enumerate((slice(None, self.n_video), slice(self.n_video, None))):
                    used = torch.zeros(n, dtype=torch.float64, device=x.device)
                    used.index_add_(0, which[part].flatten(), weight[part].flatten().double())
                    self.usage[i, kind] += used.view(GROUPS, -1).cpu()
            order = which.flatten().argsort(stable=True)
            counts = torch.bincount(which.flatten(), minlength=n).tolist()
            out, start = torch.zeros(tokens.shape, device=x.device), 0
            for e, count in enumerate(counts):
                if count:
                    at = order[start:start + count]
                    start += count
                    token = at // which.shape[1]
                    w1, w2, w3 = (w[k][e] if k in w else compress.dequantize({p: w[f"{k}.{p}"][e] for p in compress.PARTS if f"{k}.{p}" in w}, x.dtype)
                                  for k in ("w1", "w2", "w3"))
                    t = tokens[token]
                    y = (torch.nn.functional.silu(t @ w1.T) * (t @ w3.T)) @ w2.T
                    out.index_add_(0, token, y.float() * weight.flatten()[at, None])
            return out.to(x.dtype).view_as(x) + ffn.shared_experts(x)

        return forward

    def finish(self, x: torch.Tensor) -> torch.Tensor:
        """The end of their forward: from the last layer to the prediction, still in patches."""
        shift, scale = self.last.chunk(2, dim=-1)
        out = self.model.norm_out(x) * (1 + scale) + shift
        return self.model.proj_out(out.to(self.model.proj_out.weight.dtype))[:, :self.n_video].float()


def build(code_dir: Path, folder: Path, device: str, card_gb: float, amount: float = 1.0) -> Runner:
    if str(code_dir) not in sys.path:
        sys.path.append(str(code_dir))
    from accelerate import init_empty_weights
    from lingbot_video.transformer_lingbot_video import LingBotVideoTransformer3DModel

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with init_empty_weights():
        model = LingBotVideoTransformer3DModel.from_config(config)
    return Runner(model.eval(), Weights(folder), device, card_gb, amount)


def as_prompt(text: str) -> str:
    """The model was trained on descriptions in JSON. A plain sentence goes in the field for what is in the video."""
    if text.lstrip().startswith("{"):
        return text
    return json.dumps({"comprehensive_description": {"scene_content_description": text, "camera_movement_description": ""}}, ensure_ascii=False, separators=(",", ":"))


WRITER = """You prepare prompts for a video model. Turn the user's idea into the description of one continuous shot of {seconds:g} seconds.
Answer with one JSON object and nothing else, in English, with exactly these fields:
{{"comprehensive_description": {{"scene_content_description": "about 100 words: who or what is there, how it looks, what it does, the place and the light",
"camera_movement_description": "one or two sentences: where the camera is and how it moves"}},
"camera_info": {{"color": "", "frame_size": "", "shot_type_angle": "", "lens_size": "", "composition": "", "lighting": "", "lighting_type": ""}},
"prominent_elements": [{{"name": "", "description": "", "actions": [{{"timestamp": "[0.0s - 2.0s]", "action": ""}}], "location": "", "relative_size": "", "shape_and_color": "", "texture": "", "appearance_details": "", "pose": ""}}]}}
One to three prominent elements. Describe the body of an animal or a person correctly and in detail: shape, colors, legs, head. Keep everything the user says, and do not add other people, text or events."""


class HalfSize(torch.nn.Module):
    """A linear layer with its weights in 8 bits. Good enough to write a description. With ``stay`` off, the weights wait in
    the computer's memory and visit the card when they are needed: slower, with the same result."""

    def __init__(self, linear: torch.nn.Linear, device: str, stay: bool) -> None:
        super().__init__()
        self.w, self.scale = [], []  # in pieces, because the last layer has 150,000 rows. Not buffers: moving the model leaves them where they are
        for rows in linear.weight.split(16384):
            rows = rows.to(device).float()
            scale = rows.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
            small = (rows / scale).round().to(torch.int8)
            self.w.append(small if stay or device == "cpu" else small.cpu().pin_memory())
            self.scale.append(scale.to(linear.weight.dtype))
        self.bias = None if linear.bias is None else torch.nn.Parameter(linear.bias.to(device), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([torch.nn.functional.linear(x, w.to(x.device, non_blocking=True).to(x.dtype) * s) for w, s in zip(self.w, self.scale)], dim=-1)
        return out if self.bias is None else out + self.bias


class Words(torch.nn.Module):
    """The word table is 0.8 GB, and a word needs one row of it: the table waits in the computer's memory."""

    def __init__(self, table: torch.nn.Embedding) -> None:
        super().__init__()
        self.rows = [table.weight]  # in a list, so that it is not a part of the model that moves to the card

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(words.cpu(), self.rows[0]).to(words.device)


def read_json(text: str) -> dict | None:
    """The first JSON object in an answer, if it is a usable description."""
    try:
        found = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]
        return found if found["comprehensive_description"]["scene_content_description"].strip() else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


class LingBot(Model):
    kinds = ("video", "text")
    active = 8
    options = {"code_dir": None, "model_dir": None, "checkpoint": "", "card_gb": 8.0, "width": 832, "height": 480, "seconds": 5.0}

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.code, self.folder = (Path(options[k]).expanduser().resolve() for k in ("code_dir", "model_dir"))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.runner = build(self.code, self._checkpoint(options), self.device, options["card_gb"],
                            options["width"] * options["height"] * options["seconds"] / (832 * 480 * 5))
        self.texts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        from diffusers import AutoencoderKLWan
        from lingbot_video.pipeline_lingbot_video import LingBotVideoPipeline
        from lingbot_video.scheduling_dmd_student import DMDStudentScheduler
        from transformers import Qwen3VLProcessor

        self.vae = AutoencoderKLWan.from_pretrained(self.folder / "vae", torch_dtype=torch.float32)
        self.vae.enable_tiling()
        self.pipe = LingBotVideoPipeline(self.runner.model, None, None, Qwen3VLProcessor.from_pretrained(self.folder / "processor"), DMDStudentScheduler())
        self.pipe.vae = self.vae  # not registered, so that it waits outside the card

    @staticmethod
    def _checkpoint(options: dict) -> Path:
        return Path(options["checkpoint"] or Path(options["model_dir"]) / "transformer").expanduser().resolve()

    @torch.no_grad()
    def describe(self, idea: str) -> str:
        """Writes the long description that the model needs, with the language model that also reads the prompts.
        Returns the idea itself if the answer is unusable."""
        from transformers import Qwen3VLForConditionalGeneration

        writer = Qwen3VLForConditionalGeneration.from_pretrained(self.folder / "text_encoder", dtype=torch.bfloat16, use_kernels=False)
        writer.model.visual = None  # it reads pictures, and there are none
        room = (torch.cuda.mem_get_info()[0] if self.device == "cuda" else 0) - 1.1e9  # for the words written so far
        places = [(writer, "lm_head", writer.lm_head)]
        places += [(layer, name, part) for layer in writer.model.language_model.layers for name, part in layer.named_modules() if isinstance(part, torch.nn.Linear)]
        for owner, name, part in places:
            room -= part.weight.numel()
            owner.set_submodule(name, HalfSize(part, self.device, room > 0))
        writer.model.language_model.embed_tokens = Words(writer.model.language_model.embed_tokens)
        writer.to(self.device)
        words = self.pipe.processor.tokenizer
        chat = [{"role": "system", "content": WRITER.format(seconds=self.opt["seconds"])}, {"role": "user", "content": idea}]
        inputs = words(words.apply_chat_template(chat, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(self.device)
        answer = writer.generate(**inputs, max_new_tokens=1200, do_sample=False)
        text = words.decode(answer[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        del writer
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        found = read_json(text)
        return idea if found is None else json.dumps(found, ensure_ascii=False, separators=(",", ":"))

    def _text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self.texts:
            from accelerate import cpu_offload
            from transformers import Qwen3VLForConditionalGeneration

            encoder = Qwen3VLForConditionalGeneration.from_pretrained(self.folder / "text_encoder", dtype=torch.bfloat16, use_kernels=False)
            encoder.lm_head = torch.nn.Identity()
            if self.device == "cuda":
                cpu_offload(encoder, "cuda")  # it is 9 GB: its layers visit the card one after the other
            self.pipe.text_encoder = encoder
            self.texts[prompt] = tuple(x.cpu() for x in self.pipe.encode_prompt(as_prompt(prompt), device=self.device))
            self.pipe.text_encoder = None
            del encoder
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return self.texts[prompt]

    def _latents(self, prompt: str, seed: int, steps: int) -> torch.Tensor:
        o, (embeds, mask) = self.opt, self._text(prompt)
        return self.pipe(None, prompt_embeds=embeds, prompt_mask=mask, height=o["height"], width=o["width"], num_frames=int(o["seconds"] * FPS) // 4 * 4 + 1,
                         num_inference_steps=steps, guidance_scale=1.0, shift=3.0, generator=torch.Generator("cpu").manual_seed(seed), output_type="latent").frames

    def _frames(self, latents: torch.Tensor):
        """[frames, height, width, 3], from 0 to 1"""
        cuda = self.device == "cuda"
        self.runner.next = None  # the first layer, which was read again for a next step that does not come
        if cuda and torch.cuda.mem_get_info()[0] < 14e9:
            self.runner.on_card.clear()  # room for the last part, which turns the result into pictures
        if cuda:
            torch.cuda.empty_cache()
        small = cuda and torch.cuda.mem_get_info()[0] < 6e9
        if small:
            self.vae.enable_tiling(160, 160, 128, 128)  # with 16 bits 0.7 GB instead of more than 2 for a small video
        self.vae.to(self.device, torch.bfloat16 if small else torch.float32)
        frames = self.pipe._decode_latents(latents)[0]
        self.vae.to("cpu")
        if cuda:
            torch.cuda.empty_cache()
        return frames

    @torch.no_grad()
    def generate(self, prompt, seed, steps, path, keep):
        r = self.runner
        r.keep = keep
        if keep is None:  # only the full model is counted
            n = self._shape()
            r.usage = torch.zeros(n[0], len(self.kinds), *n[1:], dtype=torch.float64)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        try:
            latents = self._latents(prompt, seed, steps)
            usage, denoised = r.usage, time.time()
        finally:
            r.keep = r.usage = None
        frames = self._frames(latents)
        peak = torch.cuda.max_memory_allocated() / 1e9 if self.device == "cuda" else 0.0
        h, w = frames.shape[1:3]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                        "-crf", "14", "-pix_fmt", "yuv420p", str(path)], input=(frames * 255).round().astype("uint8").tobytes(), check=True)
        return {"total_seconds": round(time.time() - start, 1), "denoise_seconds": round(denoised - start, 1), "peak_card_gb": round(peak, 2)}, usage

    def _shape(self) -> tuple[int, int, int]:
        sizes = {self.runner.weights.files[f["ffn.router.weight"]].get_slice(f"blocks.{i}.ffn.router.weight").get_shape()[0] for i, f in self.runner.weights.layers.items()}
        if len(sizes) != 1:
            raise ValueError("This checkpoint has another number of experts in every layer: its usage cannot be counted")
        return len(self.runner.weights.layers), GROUPS, sizes.pop() // GROUPS

    @torch.no_grad()
    def drift(self, prompt, seed, steps, at, keeps):
        """The weights are read once per step: every layer runs the full model and then all the cuts."""
        r, errors, step = self.runner, [0.0] * len(keeps), [0]

        def before(*_):
            r.cuts = keeps if step[0] in at else []

        def after(_module, _inputs, joint):
            if r.cuts:
                r.compare = joint
            return joint

        def end(*_):
            if r.cuts:
                full = r.finish(r.compare)
                for i, state in enumerate(r.states):
                    errors[i] += float((r.finish(state) - full).norm() / full.norm().clamp_min(1e-12)) / len(at)
            r.cuts, r.states, r.compare = [], [], None
            step[0] += 1

        hooks = [r.model.register_forward_pre_hook(before), r.model.cp_out.register_forward_hook(after), r.model.register_forward_hook(end)]
        try:
            self._latents(prompt, seed, steps)
        finally:
            for h in hooks:
                h.remove()
            r.cuts, r.states = [], []
        return [[e] for e in errors]

    @classmethod
    def export(cls, options, keep, out, note, bits=0):
        return write(cls._checkpoint(options), Path(out), keep, bits, note)


def _write_file(src: Path, dst: Path, keep: torch.Tensor | None, bits: int, note: dict[str, str], device: str) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    new = {}
    with safe_open(src, "pt") as f:
        for name in f.keys():
            x, found = f.get_tensor(name), EXPERT.match(name)
            if found and keep is not None:
                if x.shape[0] != keep[0].numel():
                    raise ValueError(f"{name} has {x.shape[0]} experts and the cut is for {keep[0].numel()}")
                x = x[keep[int(found[1])].flatten()]
            if found and found[2] and bits:
                parts = [compress.quantize(e.to(device), bits) for e in x]  # one expert at a time: this needs little memory
                new.update({f"{name}.{p}": torch.stack([q[p] for q in parts]).cpu() for p in parts[0]})
            else:
                new[name] = x.contiguous()
    part = dst.with_name(dst.name + ".part")
    save_file(new, part, {"format": "pt", **note})
    part.replace(dst)


def write(src: Path, dst: Path, keep: torch.Tensor | None, bits: int, note: dict[str, str], devices: list[str] | None = None) -> tuple[int, int]:
    """A copy without the removed experts, and with the others in ``bits`` bits (0: as they are). Finished files are kept.
    With several graphics cards, each one works on its own file."""
    from safetensors import safe_open

    devices = devices or [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    index = json.loads((src / INDEX).read_text(encoding="utf-8"))
    if dst.resolve() == src.resolve():
        raise ValueError("Choose another folder than the source")
    if any(".ffn.experts." in name and name.endswith(tuple(f".{p}" for p in compress.PARTS)) for name in index["weight_map"]):
        raise ValueError(f"{src} is compressed already: start from the original model")
    dst.mkdir(parents=True, exist_ok=True)
    about = {"bits": bits, "kept": 1.0 if keep is None else float(keep.double().mean()), "expert_numbers": {} if keep is None else {str(i): k.flatten().nonzero().flatten().tolist() for i, k in enumerate(keep)}, **note}
    record = dst / "vmcompressor.json"
    if record.is_file():
        if json.loads(record.read_text(encoding="utf-8")) != about:
            raise ValueError(f"{dst} holds another export: use a new folder")
    elif any(dst.iterdir()):
        raise ValueError(f"{dst} is not empty")
    record.write_text(json.dumps(about), encoding="utf-8")
    shards, where, total = sorted(set(index["weight_map"].values())), {}, 0
    todo = [s for s in shards if not (dst / s).is_file()]
    free: Queue = Queue()
    for device in devices:
        free.put(device)

    def one(shard: str) -> None:
        device = free.get()
        try:
            _write_file(src / shard, dst / shard, keep, bits, note, device)
            print(f"{shard} is ready", flush=True)
        finally:
            free.put(device)

    with ThreadPoolExecutor(len(devices)) as threads:
        list(threads.map(one, todo))
    for shard in shards:
        with safe_open(dst / shard, "pt") as f:
            where.update(dict.fromkeys(f.keys(), shard))
        total += sum(b - a for a, b in (t["data_offsets"] for t in read_header(dst / shard)[0].values()))
    (dst / "config.json").write_text((src / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (dst / INDEX).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": where}, indent=1), encoding="utf-8")  # last: now it is a model
    return sum((src / s).stat().st_size for s in shards), sum((dst / s).stat().st_size for s in shards)
