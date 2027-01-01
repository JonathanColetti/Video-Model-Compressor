"""The part that is the same for every model. Usage is a tensor [layer, kind of token, head, expert]: the sum of the
router weights. A cut is a bool tensor [layer, head, expert], True = the expert stays. No model code here."""
from __future__ import annotations

import torch


def choose(weights: list[torch.Tensor], drop: float | list[float] | tuple[float, ...], active: int, kinds: list[float] | None = None, worst: float = 0.0,
           counts: list[float] | None = None) -> torch.Tensor:
    """Every head of a layer loses the same number of experts. An expert counts as much as its largest share in any kind of
    token, so that experts for sound or text are not lost among the many video tokens. ``active``: experts used per token.
    For `search`: ``drop`` may be a list with one number per layer, ``kinds`` makes a kind of token count more or less, and
    ``worst`` goes from the mean over the prompts (0) to the prompt that needs the expert most (1), and ``counts`` makes a prompt
    count more or less in the mean."""
    if not weights:
        raise ValueError("No recorded prompts to choose the experts with")
    share = torch.stack([w / w.sum(-1, keepdim=True).clamp_min(1e-12) for w in weights])
    part = torch.tensor(counts or [1.0] * len(weights), dtype=share.dtype)
    share = torch.einsum("p,p...->...", part / part.sum(), share) * (1 - worst) + share.amax(0) * worst
    if kinds is not None:
        share = share * torch.tensor(kinds, dtype=share.dtype)[None, :, None, None]
    score = share.amax(1)
    layers, _, n = score.shape
    keep = torch.zeros_like(score, dtype=torch.bool)
    drops = list(drop) if isinstance(drop, (list, tuple)) else [drop] * layers
    if len(drops) != layers:
        raise ValueError(f"`drop` has {len(drops)} numbers and the model {layers} layers with experts")
    for i, d in enumerate(drops):
        keep_n = n - round(n * d)
        if not 0 <= d < 1 or keep_n < active:
            raise ValueError(f"At least {active} of the {n} experts per head have to stay")
        keep[i].scatter_(-1, score[i].topk(keep_n, dim=-1).indices, True)
    return keep


def lost(weight: torch.Tensor, keep: torch.Tensor) -> list[float]:
    """Percent of the router weight that fell on removed experts, for each kind of token."""
    gone = (weight * (~keep)[:, None]).sum(dim=(0, 2, 3)) / weight.sum(dim=(0, 2, 3)).clamp_min(1e-12)
    return [round(100 * float(x), 2) for x in gone]
