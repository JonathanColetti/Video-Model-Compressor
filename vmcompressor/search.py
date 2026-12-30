"""Search for a cut with little damage. Tried: how the cut is spread over the layers, how much each kind of token counts,
and whether the typical or the neediest prompt decides. Score: how far the output moves from the full model."""
from __future__ import annotations

from typing import Callable

import torch

from vmcompressor import experts


def search(model, cards, weights: list[torch.Tensor], drop: float, prompts: list[dict], seed: int, steps: int, trials: int, batch: int,
           save: Callable[[dict], None]) -> tuple[torch.Tensor, list[dict]]:
    """``model``: the class, for what it is. ``cards``: from parallel.py, to run it."""
    import optuna

    if not weights or not prompts or trials < 1 or batch < 1:
        raise ValueError("The search needs recorded `choose` prompts, and at least 1 trial")
    layers, _, _, n = weights[0].shape
    others = range(1, len(model.kinds))
    space = {"slope": (-0.8, 0.8), "middle": (-0.6, 0.6), "worst": (0.0, 1.0), **{f"kind{i}": (-3.0, 3.0) for i in others}}
    compared = sorted({0, steps // 2})

    def build(q: dict) -> torch.Tensor:
        where = [i / max(layers - 1, 1) for i in range(layers)]
        shape = [max(0.05, 1 + q["slope"] * (2 * x - 1) + q["middle"] * (1 - 8 * (x - 0.5) ** 2)) for x in where]
        drops = [min(1 - model.active / n, drop * s * layers / sum(shape)) for s in shape]
        return experts.choose(weights, drops, model.active, [1.0] + [2.0 ** q[f"kind{i}"] for i in others], q["worst"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0, constant_liar=True))
    study.enqueue_trial(dict.fromkeys(space, 0.0))  # the plain cut
    rows: list[dict] = []
    while len(rows) < trials:
        asked = [study.ask() for _ in range(min(batch, trials - len(rows)))]
        keeps = [build({k: t.suggest_float(k, *limits) for k, limits in space.items()}) for t in asked]
        drifts = [errors for _, errors in sorted(cards.run("drift", [(p["text"], seed, steps, compared, keeps) for p in prompts]))]
        for t, keep, errors in zip(asked, keeps, zip(*drifts)):
            value = (sum(errors) / len(errors) + max(errors)) / 2  # the typical and the worst prompt
            study.tell(t, value)
            rows.append({"trial": t.number, "score": value, "removed": 1 - float(keep.double().mean()), "settings": t.params,
                         "errors": {p["name"]: e for p, e in zip(prompts, errors)}})
        save({"drop": drop, "steps_compared": compared, "trials": rows})
        best = min(rows, key=lambda r: r["score"])
        print(f"{len(rows)}/{trials} trials: plain cut {rows[0]['score']:.4f}, best {best['score']:.4f} (trial {best['trial']})", flush=True)
    return build(best["settings"]), rows
