"""Search for a cut with little damage. Tried: how the cut is spread over the layers, how much each kind of token counts,
and whether the typical or the neediest prompt decides. Score: how far the output moves from the full model."""
from __future__ import annotations

from typing import Callable

import torch

from vmcompressor import experts

ALGORITHMS = ("tpe", "cmaes", "random")
POINTS = 6  # the curve over the layers goes through this many points


def spread(shape: list[float], drop: float, most: float) -> list[float]:
    """Scale ``shape`` so that the mean is ``drop`` and no layer loses more than ``most``."""
    if not 0 <= drop <= most:
        raise ValueError(f"drop has to be between 0 and {most:.2f}")
    low, high = 0.0, most / min(shape)
    for _ in range(60):
        middle = (low + high) / 2
        if sum(min(most, middle * s) for s in shape) / len(shape) < drop:
            low = middle
        else:
            high = middle
    return [min(most, high * s) for s in shape]


def curve(points: list[float], layers: int) -> list[float]:
    """One factor per layer: 2 to the power of the straight lines between the points."""
    out = []
    for i in range(layers):
        x = i / max(layers - 1, 1) * (len(points) - 1)
        left = min(int(x), len(points) - 2)
        out.append(2 ** (points[left] + (x - left) * (points[left + 1] - points[left])))
    return out


def sampler(algorithm: str, seed: int, batch: int):
    import optuna

    if algorithm == "tpe":
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, constant_liar=True)
    if algorithm == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=seed, popsize=max(batch, 5))
    if algorithm == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    raise ValueError(f"Unknown algorithm {algorithm}. There are: {', '.join(ALGORITHMS)}")


def value(errors: list[float]) -> float:
    return (sum(errors) / len(errors) + max(errors)) / 2  # the typical and the worst prompt


def search(model, cards, weights: list[torch.Tensor], drop: float, prompts: list[dict], final_prompts: list[dict], seed: int, steps: int, trials: int,
           batch: int, algorithm: str, old: dict | None, save: Callable[[dict], None]) -> tuple[torch.Tensor, dict]:
    """``model``: the class, for what it is. ``cards``: from parallel.py, to run it. ``old``: a search that stopped, to go on with."""
    import optuna

    if not weights or not prompts or trials < 1 or batch < 1:
        raise ValueError("The search needs recorded `choose` prompts, and at least 1 trial")
    layers, _, _, n = weights[0].shape
    others = range(1, len(model.kinds))
    limits = {**{f"layers{i}": (-2.0, 2.0) for i in range(POINTS)}, "worst": (0.0, 1.0), **{f"kind{i}": (-3.0, 3.0) for i in others}}
    space = {k: optuna.distributions.FloatDistribution(*v) for k, v in limits.items()}
    compared = sorted({0, steps // 2})
    setup = {"drop": drop, "steps_compared": compared, "algorithm": algorithm, "prompts": [p["name"] for p in prompts], "final_prompts": [p["name"] for p in final_prompts]}

    def build(q: dict) -> torch.Tensor:
        drops = spread(curve([q[f"layers{i}"] for i in range(POINTS)], layers), drop, 1 - model.active / n)
        return experts.choose(weights, drops, model.active, [1.0] + [2.0 ** q[f"kind{i}"] for i in others], q["worst"])

    def measure(keeps: list[torch.Tensor], on: list[dict]) -> list[dict]:
        drifts = [errors for _, errors in sorted(cards.run("drift", [(p["text"], seed, steps, compared, keeps) for p in on]))]
        return [{p["name"]: e for p, e in zip(on, errors)} for errors in zip(*drifts)]

    rows: list[dict] = []
    if old:
        if {k: old.get(k) for k in setup} != setup:
            raise ValueError("This search was started with other settings: choose another name")
        rows = old["trials"]
        print(f"Going on after {len(rows)} trials", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=sampler(algorithm, len(rows), batch))
    for r in rows:
        study.add_trial(optuna.trial.create_trial(params=r["settings"], distributions=space, value=r["score"]))
    if not rows:
        study.enqueue_trial(dict.fromkeys(space, 0.0))  # the plain cut
    while len(rows) < trials:
        asked = [study.ask(space) for _ in range(min(batch, trials - len(rows)))]
        keeps = [build(t.params) for t in asked]
        for t, keep, errors in zip(asked, keeps, measure(keeps, prompts)):
            study.tell(t, value(list(errors.values())))
            rows.append({"trial": t.number, "score": value(list(errors.values())), "removed": 1 - float(keep.double().mean()), "settings": t.params, "errors": errors})
        save({**setup, "trials": rows})
        best = min(rows, key=lambda r: r["score"])
        print(f"{len(rows)}/{trials} trials: plain cut {rows[0]['score']:.4f}, best {best['score']:.4f} (trial {best['trial']})", flush=True)

    # Many trials on few prompts find lucky ones. So the best are measured again, on prompts that the search did not see.
    last = sorted(rows[1:], key=lambda r: r["score"])[:7] if final_prompts else []
    if last:
        last = [rows[0], *last]
        for r, errors in zip(last, measure([build(r["settings"]) for r in last], final_prompts)):
            r["final_errors"], r["final_score"] = errors, value(list(errors.values()))
        best = min(last, key=lambda r: r["final_score"])
        print(f"On {len(final_prompts)} other prompts: plain cut {rows[0]['final_score']:.4f}, best {best['final_score']:.4f} (trial {best['trial']})", flush=True)
    else:
        best = min(rows, key=lambda r: r["score"])
    result = {**setup, "trials": rows, "best": best["trial"]}
    save(result)
    return build(best["settings"]), result
