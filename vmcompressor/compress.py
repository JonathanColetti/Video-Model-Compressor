"""Store weights in 2, 3 or 4 bits. Every group of 64 numbers gets its own scale and lowest value, fitted with least squares.
A simple method, on purpose: any card can unpack it, and it needs no training and no example videos."""
from __future__ import annotations

import torch

GROUP = 64
WIDTHS = {2: (2,), 3: (2, 1), 4: (4,)}  # 3 bits are stored as a part of 2 and a part of 1
PARTS = ("low", "scale", "codes0", "codes1")


def quantize(x: torch.Tensor, bits: int, rounds: int = 10) -> dict[str, torch.Tensor]:
    """``x`` [..., n] with n a multiple of 64. Returns the parts, to be saved as `name.part`."""
    if bits not in WIDTHS:
        raise ValueError(f"bits has to be one of {', '.join(map(str, WIDTHS))}")
    if x.shape[-1] % GROUP:
        raise ValueError(f"The last side has to be a multiple of {GROUP}, not {x.shape[-1]}")
    g, top = x.float().unflatten(-1, (-1, GROUP)), 2**bits - 1
    middle, spread = g.mean(-1, keepdim=True), g.std(-1, keepdim=True)
    best, best_error = None, None
    for width in (1.5, 2.0, 2.5, 3.0):  # where to start: few bits want a narrow range that cuts off the outliers
        low = torch.maximum(g.amin(-1, keepdim=True), middle - width * spread)
        scale = ((torch.minimum(g.amax(-1, keepdim=True), middle + width * spread) - low) / top).clamp_min(1e-12)
        for _ in range(rounds):
            q = ((g - low) / scale).round().clamp(0, top)
            qm = q.mean(-1, keepdim=True)
            var = ((q - qm) ** 2).sum(-1, keepdim=True)
            fitted = ((q - qm) * (g - middle)).sum(-1, keepdim=True) / var.clamp_min(1e-12)
            scale = torch.where((var > 0) & (fitted > 1e-12), fitted, scale)
            low = middle - scale * qm
        low, scale = low.bfloat16(), scale.bfloat16()  # as they are stored, so that the codes fit them
        q = ((g - low.float()) / scale.float()).round().clamp(0, top)
        error = ((q * scale.float() + low.float() - g) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, best_error = [low, scale, q], error
        else:
            better = error < best_error
            best = [torch.where(better, new, old) for new, old in zip((low, scale, q), best)]
            best_error = torch.minimum(error, best_error)
    low, scale, codes = best[0], best[1], best[2].to(torch.uint8).flatten(-2)
    out = {"low": low.squeeze(-1).contiguous(), "scale": scale.squeeze(-1).contiguous()}
    for i, width in enumerate(WIDTHS[bits]):
        part = (codes & (2**width - 1)).unflatten(-1, (-1, 8 // width))
        out[f"codes{i}"] = (part << torch.arange(0, 8, width, dtype=torch.uint8, device=x.device)).sum(-1).to(torch.uint8)
        codes = codes >> width
    return out


def dequantize(parts: dict[str, torch.Tensor], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    low, scale = parts["low"], parts["scale"]
    n, codes, shift = low.shape[-1] * GROUP, None, 0
    for name in ("codes0", "codes1"):
        if name in parts:
            packed = parts[name]
            width = 8 * packed.shape[-1] // n
            part = (packed[..., None] >> torch.arange(0, 8, width, dtype=torch.uint8, device=packed.device)) & (2**width - 1)
            part = part.flatten(-2)
            codes = part if codes is None else codes | (part << shift)
            shift += width
    return (codes.unflatten(-1, (-1, GROUP)).float() * scale[..., None].float() + low[..., None].float()).flatten(-2).to(dtype)
