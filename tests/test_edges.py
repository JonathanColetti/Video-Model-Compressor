"""Small things that went wrong once, or nearly."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import setup_magi2_lite as setup
from vmcompressor import experts, score, vbench_score
from vmcompressor.cli import main, settings
from vmcompressor.models.base import Model
from vmcompressor.parallel import Cards
from vmcompressor.project import load_prompts


def video(path, size="64x48", extra=()):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=s={size}:r=10:d=1", *extra, str(path)], check=True)
    return path


def test_frames_are_every_4th_of_the_video(tmp_path):
    path = video(tmp_path / "a.mp4")
    everything = score.frames(path, 1)
    assert everything.shape == (10, 48, 64, 3)
    assert np.array_equal(score.frames(path), everything[::4])


def test_frames_of_a_file_with_two_videos(tmp_path):
    path = video(tmp_path / "two.mp4", extra=("-f", "lavfi", "-i", "color=s=32x32:d=1", "-map", "0", "-map", "1"))
    assert score.frames(path).shape[1:] == (48, 64, 3)


def test_videos_that_cannot_be_scored_say_why(tmp_path):
    with pytest.raises(ValueError, match="at least 24 pixels"):
        score.picture(video(tmp_path / "small.mp4", "16x16"))


def test_prompts_with_the_same_short_text_keep_their_own_video(tmp_path):
    prompts = [p for p in load_prompts("vbench_full") if p["short"] == "The bund Shanghai, oil painting"]
    assert len(prompts) == 2
    for p in prompts:
        (tmp_path / f"{p['name']}.mp4").write_text(p["name"])
    vbench_score.lay_out(prompts, tmp_path, tmp_path / "out")
    assert {f.read_text() for f in (tmp_path / "out" / "videos").iterdir()} == {p["name"] for p in prompts}


def test_more_cards_than_allowed(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    with pytest.raises(ValueError, match="allows only 2"):
        Cards(Model, {}, 4)


def test_a_number_for_every_layer():
    use = torch.rand(3, 1, 2, 8).double()
    with pytest.raises(ValueError, match="2 numbers and the model 3 layers"):
        experts.choose([use], [0.25, 0.25], active=2)
    assert torch.equal(experts.choose([use], (0.25, 0.25, 0.25), active=2), experts.choose([use], 0.25, active=2))


@pytest.mark.parametrize("change, message", [({"name": "a\\b"}, "without /"), ({"text": None}, "has no text"), ({"use": "both"}, "choose or test")])
def test_own_prompts_are_checked(tmp_path, change, message):
    prompt = {"name": "a", "type": "b", "use": "test", "text": "c", **change}
    (tmp_path / "p.json").write_text(json.dumps({"prompts": [{k: v for k, v in prompt.items() if v is not None}]}))
    with pytest.raises(ValueError, match=message):
        load_prompts(tmp_path / "p.json")


def test_start_takes_both_files_of_a_search(tmp_path, capsys):
    (tmp_path / "a.json").write_text(json.dumps({"search": {"settings": {"worst": 0.5}}}))
    (tmp_path / "a_search.json").write_text(json.dumps({"best": 1, "trials": [{"trial": 0, "settings": {}}, {"trial": 1, "settings": {"worst": 0.5}}]}))
    (tmp_path / "plain.json").write_text("{}")
    assert settings(tmp_path / "a.json") == settings(tmp_path / "a_search.json") == {"worst": 0.5}
    with pytest.raises(ValueError, match="not from a finished search"):
        settings(tmp_path / "plain.json")
    assert main(["map", str(tmp_path), "--name", "x"]) == 2


def test_setup_tells_comfyui_about_every_models_folder(tmp_path):
    for folder in ("/mnt/models2", "/mnt/models", "/mnt/models"):
        setup.tell_comfy(tmp_path, Path(folder))
    text = (tmp_path / "extra_model_paths.yaml").read_text("utf-8")
    assert text.count("base_path") == 2 and "magi2_lite:" in text and "magi2_lite_1:" in text


def test_setup_copies_our_node_with_its_licences(tmp_path):
    (tmp_path / "custom_nodes").mkdir()
    setup.install_our_node(tmp_path)
    ours = tmp_path / "custom_nodes" / "Video-Model-Compressor"
    assert all((ours / f).exists() for f in ("__init__.py", "LICENSE", "NOTICE", "licenses", "vmcompressor/recipes", "example_workflows"))


def test_setup_sees_a_model_from_an_older_list(tmp_path):
    now = [k.flatten().nonzero().flatten().tolist() for k in torch.load(setup.RECIPE, weights_only=True)]
    for numbers, older in ((now, False), ([now[0][1:], *now[1:]], True)):
        (tmp_path / "vmcompressor.json").write_text(json.dumps({"expert_numbers": {str(i + 2): n for i, n in enumerate(numbers)}}))
        assert setup.is_older(tmp_path) is older
    assert setup.free_gb(tmp_path / "not" / "there") > 0 and not (tmp_path / "not").exists()


def test_node_says_what_is_missing(monkeypatch):
    import sys
    import types

    from vmcompressor.comfyui import NODE_CLASS_MAPPINGS

    monkeypatch.setitem(sys.modules, "nodes", types.SimpleNamespace(NODE_CLASS_MAPPINGS={}))
    assert "https://github.com/alisson-anjos" in NODE_CLASS_MAPPINGS["VMCompressorLoadMagi2"].VALIDATE_INPUTS("Install MAGI-2-ComfyUI first")
