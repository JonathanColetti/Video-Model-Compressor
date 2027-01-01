"""What a model has to offer. Everything else in this tool works without knowing the model."""
from __future__ import annotations

from pathlib import Path

import torch


class Model:
    kinds: tuple[str, ...] = ("video",)  # kinds of token that are counted apart, in the order of the usage tensor
    outputs: tuple[str, ...] = ("video",)  # what the model makes, in the order of the errors of `drift`
    active: int = 8  # experts that each token uses per head
    options: dict[str, object] = {}  # settings with their defaults, given as --set name=value. None: required

    @classmethod
    def check(cls, given: dict) -> dict:
        """Fill in the defaults. Text from the command line becomes a number where the default is one.
        There are no yes/no settings yet: text like "false" would count as yes."""
        unknown = set(given) - set(cls.options)
        if unknown:
            raise ValueError(f"Unknown setting {', '.join(sorted(unknown))}. This model has: {', '.join(cls.options)}")
        out = {k: type(d)(given.get(k, d)) if isinstance(d, (int, float)) and not isinstance(d, bool) else given.get(k, d) for k, d in cls.options.items()}
        gone = [k for k, v in out.items() if v is None]
        if gone:
            raise ValueError(f"Required setting: {', '.join(gone)}")
        return {k: str(v) if isinstance(v, Path) else v for k, v in out.items()}

    def __init__(self, **options) -> None:
        self.opt = options

    def generate(self, prompt: str, seed: int, steps: int, path: Path, keep: torch.Tensor | None) -> tuple[dict, torch.Tensor | None]:
        """Make one video at ``path``, only with the experts in ``keep`` (None: all of them).
        Returns the measurements (total_seconds, peak_card_gb, ...; "failed" if it did not work) and the usage tensor."""
        raise NotImplementedError

    def drift(self, prompt: str, seed: int, steps: int, at: list[int], keeps: list[torch.Tensor]) -> list[list[float]]:
        """For `search`: how far the output moves when only the experts of each cut are left. Run the full model, and at the
        steps ``at`` (from 0) give every cut exactly the same input. Returns for every cut one relative error per output; 0 is no change."""
        raise NotImplementedError("this model cannot be searched yet")

    @classmethod
    def export(cls, options: dict, keep: torch.Tensor, out: Path, note: dict[str, str], bits: int = 0) -> tuple[int, int]:
        """Write a checkpoint without the removed experts, and with the others in ``bits`` bits (0: as they are). Returns the size before and after, in bytes. See export.py."""
        raise NotImplementedError("this model cannot be exported yet")
