"""A pretend model for trying the tool and for the tests. It needs no card and draws a noisy test picture."""
from __future__ import annotations

import subprocess
import time
import zlib

import torch

from vmcompressor.models.base import Model


class Toy(Model):
    kinds = ("video", "audio")
    active = 2
    options = {"layers": 3, "heads": 2, "experts": 16}

    def generate(self, prompt, seed, steps, path, keep):
        start, o = time.time(), self.opt
        g = torch.Generator().manual_seed(zlib.crc32(prompt.encode()) + seed)
        scores = torch.rand(o["layers"], len(self.kinds), o["heads"], o["experts"], generator=g, dtype=torch.float64) ** 4
        if keep is not None:
            scores = scores * keep[:, None]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=160x96:rate=12:duration=1,noise=alls=10:all_seed={seed}",
                        "-pix_fmt", "yuv420p", str(path)], check=True)
        return {"total_seconds": round(time.time() - start, 1), "peak_card_gb": 0.0}, scores

    def drift(self, prompt, seed, steps, at, keeps):
        g = torch.Generator().manual_seed(zlib.crc32(prompt.encode()) + seed)
        o = self.opt
        scores = torch.rand(o["layers"], len(self.kinds), o["heads"], o["experts"], generator=g, dtype=torch.float64) ** 4
        matters = torch.linspace(3.0, 0.3, o["layers"], dtype=torch.float64)[:, None, None, None]  # the first layers matter most
        return [float((scores * matters * ~k[:, None]).sum() / (scores * matters).sum()) for k in keeps]
