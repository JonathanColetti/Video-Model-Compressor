"""Two standard numbers from CLIP: does the video show what the prompt asks for, and does it stay the same scene?
Needs `pip install transformers pillow`; the model is a 600 MB download. CLIP reads only the first 77 tokens of a prompt."""
from __future__ import annotations

from pathlib import Path

NAME = "openai/clip-vit-base-patch32"


class Clip:
    def __init__(self) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch, self.device = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.processor = CLIPModel.from_pretrained(NAME).to(self.device).eval(), CLIPProcessor.from_pretrained(NAME)

    def __call__(self, video: Path, prompt: str) -> tuple[float, float]:
        from PIL import Image

        from vmcompressor.score import frames

        pictures = [Image.fromarray(f.astype("uint8")) for f in frames(video, 8)]
        inputs = self.processor(text=[prompt], images=pictures, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs)
        i, t = (self.torch.nn.functional.normalize(x.float(), dim=-1) for x in (out.image_embeds, out.text_embeds))
        steady = (i[1:] * i[:-1]).sum(-1).mean() if len(i) > 1 else 1.0  # one picture cannot change
        return 100 * float((i @ t.T).mean()), 100 * float(steady)
