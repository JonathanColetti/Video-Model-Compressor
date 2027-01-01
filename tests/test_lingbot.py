"""Our small-card version against the original code, on a tiny model with random weights. Needs LINGBOT_CODE=folder of lingbot-video."""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

CODE = os.environ.get("LINGBOT_CODE")
if not CODE:
    pytest.skip("LINGBOT_CODE is not set", allow_module_level=True)
sys.path.insert(0, CODE)
from lingbot_video.transformer_lingbot_video import LingBotVideoTransformer3DModel  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from vmcompressor.models import lingbot  # noqa: E402

CONFIG = dict(patch_size=(1, 2, 2), in_channels=4, out_channels=4, hidden_size=256, num_attention_heads=2, depth=3, intermediate_size=256, text_dim=32, freq_dim=32,
              axes_dims=(32, 48, 48), axes_lens=(64, 64, 64), num_experts=32, num_experts_per_tok=8, moe_intermediate_size=128, n_shared_experts=1, n_group=4, topk_group=2,
              routed_scaling_factor=2.5)
INPUT = dict(hidden_states=torch.randn(1, 4, 3, 8, 8, generator=torch.Generator().manual_seed(1)), timestep=torch.tensor([700.0]),
             encoder_hidden_states=torch.randn(1, 9, 32, generator=torch.Generator().manual_seed(2)), encoder_attention_mask=torch.ones(1, 9), return_dict=False)


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    torch.manual_seed(0)
    model = LingBotVideoTransformer3DModel(**CONFIG).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    for b in model.blocks:
        b.ffn.router.e_score_correction_bias.normal_(std=0.1)
    folder = tmp_path_factory.mktemp("tiny")
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, folder / "a.safetensors")
    (folder / lingbot.INDEX).write_text(json.dumps({"metadata": {}, "weight_map": dict.fromkeys(state, "a.safetensors")}))
    (folder / "config.json").write_text(json.dumps(dict(model.config)))
    return model, folder


def far(a, b):
    return float((a - b).norm() / b.norm())


def some_cut(seed=3, stay=5):
    order = torch.rand(3, 4, 8, generator=torch.Generator().manual_seed(seed)).argsort(-1)
    return order < stay


@torch.no_grad()
@pytest.mark.parametrize("card_gb", [0.0, 100.0])
def test_same_output_as_the_original(original, card_gb, monkeypatch):
    model, folder = original
    monkeypatch.delattr(torch, "_grouped_mm", raising=False)  # only for cards: without it they use a loop
    runner = lingbot.build(Path(CODE), folder, "cpu", card_gb)
    runner.usage = torch.zeros(3, 2, 4, 8, dtype=torch.float64)
    for _ in range(2):  # the second time some layers are already there
        assert far(runner.model(**INPUT)[0], model(**INPUT)[0]) < 1e-5
    tokens = runner.usage.sum((2, 3))
    assert torch.allclose(tokens, torch.tensor([[48.0, 9.0]], dtype=torch.float64) * 2 * 2.5)  # every token gives 2.5 per step


@torch.no_grad()
def test_switched_off_is_the_same_as_removed(original, tmp_path):
    _, folder = original
    cut, runner = some_cut(), lingbot.build(Path(CODE), folder, "cpu", 0.0)
    full = runner.model(**INPUT)[0]
    runner.keep = cut
    off = runner.model(**INPUT)[0]
    assert far(off, full) > 1e-3
    lingbot.write(folder, tmp_path / "cut", cut, 0, {}, ["cpu"])
    assert far(lingbot.build(Path(CODE), tmp_path / "cut", "cpu", 0.0).model(**INPUT)[0], off) < 1e-5
    errors = {}
    for bits in (2, 4):
        before, after = lingbot.write(folder, tmp_path / str(bits), cut, bits, {}, ["cpu"])
        assert after < before
        errors[bits] = far(lingbot.build(Path(CODE), tmp_path / str(bits), "cpu", 0.0).model(**INPUT)[0], off)
    assert errors[4] < errors[2] / 2


@torch.no_grad()
def test_drift_side_by_side(original):
    _, folder = original
    runner = lingbot.build(Path(CODE), folder, "cpu", 0.0)
    model = object.__new__(lingbot.LingBot)
    model.runner = runner
    model._latents = lambda *_: [runner.model(**INPUT) for _ in range(2)]
    cuts = [torch.ones(3, 4, 8, dtype=torch.bool), some_cut(), some_cut(5, 4)]
    got = [e for e, in model.drift("", 0, 2, [1], cuts)]
    full, want = runner.model(**INPUT)[0], []
    for cut in cuts:
        runner.keep = cut
        want.append(far(runner.model(**INPUT)[0], full))
    assert got[0] < 1e-6 and got == pytest.approx(want, abs=1e-5)


def test_reads_the_written_description():
    good = {"comprehensive_description": {"scene_content_description": "A fox {walks}.", "camera_movement_description": ""}}
    assert lingbot.read_json("Here it is:\n```json\n" + json.dumps(good) + "\n```") == good
    for bad in ("A fox.", "{broken", "{}", '{"comprehensive_description": "a fox"}', '{"comprehensive_description": {"scene_content_description": " "}}'):
        assert lingbot.read_json(bad) is None
    assert lingbot.as_prompt(json.dumps(good)) == json.dumps(good)


def test_a_compressed_model_is_not_compressed_again(original, tmp_path):
    _, folder = original
    lingbot.write(folder, tmp_path / "small", None, 2, {}, ["cpu"])
    with pytest.raises(ValueError, match="compressed already"):
        lingbot.write(tmp_path / "small", tmp_path / "again", some_cut(), 2, {}, ["cpu"])
    assert not (tmp_path / "again").exists()


@torch.no_grad()
def test_nothing_stays_on_the_card_after_an_error(original):
    runner = lingbot.build(Path(CODE), original[1], "cpu", 0.0)
    runner._choose = lambda *_: 1 / 0
    with pytest.raises(ZeroDivisionError):
        runner.model(**INPUT)
    block = runner.model.blocks[0]
    assert block.attn.to_q.weight is None and runner.expert_weights == {}
