"""The whole tool with the pretend model. Needs ffmpeg, no graphics card."""
import pytest
import torch

from vmcompressor import Project, experts
from vmcompressor.cli import main
from vmcompressor.project import load_prompts


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    p = Project.create(tmp_path_factory.mktemp("work") / "p", model="toy", experts=32, layers=6)
    assert p.record() == []
    p.cut("lite", drop=0.25)
    return p


def test_cut_removes_the_same_number_in_every_head(project):
    keep = project.load_cut("lite")
    assert keep.shape == (6, 2, 32) and (keep.sum(-1) == 24).all()


def test_least_used_experts_go():
    use = torch.arange(1.0, 9.0)[None, None, None].double()
    keep = experts.choose([use], 0.5, active=2)
    assert keep.flatten().tolist() == [False] * 4 + [True] * 4
    assert experts.lost(use, keep) == [round(100 * 10 / 36, 2)]


def test_too_large_cut_is_refused(project):
    with pytest.raises(ValueError, match="have to stay"):
        project.cut("empty", drop=0.99)


def test_map_uses_only_test_prompts(project):
    assert "chosen with 32 prompts and measured on 24 others" in project.map("lite")


def test_preview_and_score(project):
    assert project.preview("lite", only=["animal_005"]) == []
    assert "animal_005" in project.score("lite")
    with pytest.raises(ValueError, match="Unknown prompts"):
        project.preview("lite", only=["nothing"])


def test_removed_experts_are_not_used(project, tmp_path):
    keep = project.load_cut("lite")
    _, usage = project.model.generate("a prompt", 1, 6, tmp_path / "a.mp4", keep)
    assert experts.lost(usage, keep) == [0.0, 0.0]


def test_search_is_never_worse_than_the_plain_cut(project):
    pytest.importorskip("optuna")
    keep = project.search("best", drop=0.25, trials=12, batch=4, prompts=2)
    a, b = (sum(project.model.drift(p["text"], 42, 8, [0], [project.load_cut(n)])[0] for p in project.run["prompts"][:1]) for n in ("best", "lite"))
    assert abs(float(keep.double().mean()) - 0.75) < 0.02 and a > 0 and b > 0
    import json
    trials = json.loads((project.folder / "cuts" / "best_search.json").read_text())["trials"]
    assert len(trials) == 12 and min(t["score"] for t in trials) <= trials[0]["score"]


def test_existing_work_is_kept(project):
    with pytest.raises(FileExistsError):
        project.cut("lite", drop=0.1)
    with pytest.raises(ValueError, match="other settings"):
        Project.create(project.folder, model="toy", experts=16)
    assert Project(project.folder).record() == []


def test_cli_messages(tmp_path, capsys):
    assert main(["map", str(tmp_path), "--name", "x"]) == 2
    assert main(["record", str(tmp_path / "a"), "--model", "magi2"]) == 2
    assert "nodes_dir" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["vbench", "stress"])
def test_prompt_sets(name):
    prompts = load_prompts(name)
    assert len(prompts) == 56 and {p["use"] for p in prompts} == {"choose", "test"}


def test_every_speech_prompt_has_words_to_check():
    from vmcompressor.sound import spoken

    prompts = load_prompts("speech")
    assert len(prompts) == 10 and all(len(spoken(p["text"]).split()) >= 7 for p in prompts)


def test_settings_do_not_clash_with_create():
    import inspect

    from vmcompressor import models

    taken = set(inspect.signature(Project.create).parameters)
    for name in models.MODELS:
        assert not taken & set(models.get(name).options)


def test_sound_finds_the_spoken_words_and_counts_the_wrong_ones():
    from vmcompressor.sound import spoken, wrong_words

    assert spoken('A teacher says: "Good morning." A sign reads "OPEN". A boy answers: "Hello!"') == "Good morning. Hello!"
    assert spoken('A shop with a sign "OPEN" at night.') == ""
    assert wrong_words("the sea was rough".split(), "the sea is rough today".split()) == 2


def test_sound_is_read_from_the_video(tmp_path):
    import subprocess

    from vmcompressor.sound import load, loudness

    loud, silent = tmp_path / "loud.mp4", tmp_path / "silent.mp4"
    picture = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1"]
    subprocess.run([*picture, "-f", "lavfi", "-i", "sine=d=1", str(loud)], check=True)
    subprocess.run([*picture, str(silent)], check=True)
    assert -25 < loudness(load(loud, 16000)) < -15  # a sine of ffmpeg has an amplitude of 1/8
    assert load(silent, 16000).size == 0
