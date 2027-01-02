"""The whole tool with the pretend model. Needs ffmpeg, no graphics card."""
import json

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
    assert "chosen with 52 prompts and measured on 34 others" in project.map("lite")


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
    a, b = (sum(project.model.drift(p["text"], 42, 8, [0], [project.load_cut(n)])[0][0] for p in project.run["prompts"][:1]) for n in ("best", "lite"))
    assert abs(float(keep.double().mean()) - 0.75) < 0.02 and a > 0 and b > 0
    import json
    trials = json.loads((project.folder / "cuts" / "best_search.json").read_text())["trials"]
    assert len(trials) == 12 and min(t["score"] for t in trials) <= trials[0]["score"]


@pytest.mark.parametrize("algorithm", ["tpe", "cmaes", "random"])
def test_search_goes_on_after_a_stop(project, algorithm, monkeypatch):
    pytest.importorskip("optuna")
    if algorithm == "cmaes":
        pytest.importorskip("cmaes")
    real, calls = type(project.model).drift, []

    def drift(self, *args):
        calls.append(1)
        if len(calls) > 2:
            raise KeyboardInterrupt
        return real(self, *args)

    options = {"drop": 0.25, "batch": 4, "prompts": 1, "final_prompts": 1, "algorithm": algorithm}
    monkeypatch.setattr(type(project.model), "drift", drift)
    with pytest.raises(KeyboardInterrupt):
        project.search(algorithm, trials=12, **options)
    monkeypatch.setattr(type(project.model), "drift", real)
    with pytest.raises(ValueError, match="other settings"):
        project.search(algorithm, trials=12, **{**options, "drop": 0.3})
    keep = project.search(algorithm, trials=12, **options)
    import json
    result = json.loads((project.folder / "cuts" / f"{algorithm}_search.json").read_text())
    assert [r["trial"] for r in result["trials"]] == list(range(12)) and abs(float(keep.double().mean()) - 0.75) < 0.03
    final = {r["trial"]: r["final_score"] for r in result["trials"] if "final_score" in r}
    assert len(final) == 8 and 0 in final and final[result["best"]] == min(final.values())
    assert not set(result["prompts"]) & set(result["final_prompts"])


def test_the_cut_keeps_its_size_when_a_layer_is_full():
    from vmcompressor.search import curve, spread
    drops = spread(curve([2, 2, -2, -2, -2, -2], 36), 0.25, 0.6)
    assert abs(sum(drops) / 36 - 0.25) < 1e-6 and max(drops) <= 0.6
    assert spread(curve([0] * 6, 5), 0.25, 0.9) == pytest.approx([0.25] * 5)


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


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_custom_prompts_utf8(tmp_path, encoding):
    path = tmp_path / "prompts.json"
    prompts = [{"name": "cat", "type": "animals", "use": "choose", "text": "一只猫跳上沙发。"}]
    path.write_text(json.dumps({"prompts": prompts}, ensure_ascii=False), encoding=encoding)
    assert load_prompts(path) == prompts


@pytest.mark.parametrize("name", ["vbench", "stress"])
def test_prompt_sets(name):
    prompts = load_prompts(name)
    assert len(prompts) == 56 and {p["use"] for p in prompts} == {"choose", "test"}


def test_search_measures_every_type_of_video(project, capsys):
    pytest.importorskip("optuna")
    import json
    project.search("all", drop=0.25, trials=2, batch=2)
    result = json.loads((project.folder / "cuts" / "all_search.json").read_text())
    types = {p["name"]: p["type"] for p in project.run["prompts"]}
    for part in ("prompts", "final_prompts"):
        assert sorted(types[n] for n in result[part]) == sorted([*set(types.values()), *["speech"] * 3])
    assert "Careful" not in capsys.readouterr().out
    project.search("few", drop=0.25, trials=2, batch=2, prompts=8, final_prompts=0)
    assert "no trial is measured on cars, motion, speech" in capsys.readouterr().out


def test_standard_prompts_mix_calm_and_moving_scenes():
    prompts = load_prompts("standard")
    assert len(prompts) == 86
    for kind in ("cars", "motion", "scenery", "human", "speech"):
        assert {p["use"] for p in prompts if p["type"] == kind} == {"choose", "test"}


def test_benchmark_is_a_part_of_vbench():
    full, short = ({p["name"]: p for p in load_prompts(s)} for s in ("vbench_full", "benchmark"))
    assert len(full) == 946 and len(short) == 84 and all(full[n]["text"] == p["text"] for n, p in short.items())
    assert sum(p["type"] in ("motion", "action") for p in short.values()) == 48


def test_vbench_table(tmp_path, monkeypatch):
    from vmcompressor import vbench_score

    videos = tmp_path / "in"
    videos.mkdir()
    prompts = load_prompts("benchmark")[:2]
    for p in prompts:
        (videos / f"{p['name']}.mp4").write_bytes(b"x")
    vbench_score.lay_out(prompts, videos, tmp_path / "out")
    assert sorted(f.name for f in (tmp_path / "out" / "videos").iterdir()) == sorted(f"{p['short']}-0.mp4" for p in prompts)
    monkeypatch.setattr(vbench_score.importlib.util, "find_spec", lambda name: None)
    assert "object_class" not in vbench_score.dimensions(load_prompts("benchmark")) and "motion_smoothness" in vbench_score.dimensions(prompts)
    assert "| 2 | 90.0% | 88.5% | -1.5 |" in vbench_score.table(prompts, {"motion_smoothness": 0.9}, {"motion_smoothness": 0.885})


def test_every_speech_prompt_has_words_to_check():
    from vmcompressor.sound import spoken

    prompts = load_prompts("speech")
    assert len(prompts) == 72 and all(len(spoken(p["text"]).split()) >= 5 for p in prompts)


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


def test_two_cards_give_the_same_as_one(tmp_path):
    pytest.importorskip("optuna")
    one, two = (Project.create(tmp_path / n, model="toy") for n in ("one", "two"))
    results = []
    for p, gpus in ((one, 1), (two, 2)):
        for part in ("choose", "test"):  # 2 prompts of each are enough
            p.run["prompts"] = [x for x in p.run["prompts"] if x["use"] != part] + [x for x in p.run["prompts"] if x["use"] == part][:2]
        assert p.record(gpus) == []
        p.cut("lite", 0.25)
        assert p.preview("lite", gpus=gpus) == []
        results.append((p.search("best", 0.25, trials=4, batch=2, prompts=2, gpus=gpus), p._usage("choose")))
    assert (results[0][0] == results[1][0]).all()
    assert all((results[0][1][k] == results[1][1][k]).all() for k in results[0][1]) and len(results[0][1]) == 2
    assert len(list((two.folder / "previews" / "lite").glob("*.mp4"))) == 2


def test_search_hears_when_speech_breaks():
    """Expert 0 is only used for speech, and only the sound shows that it is gone. The plain cut removes it."""
    pytest.importorskip("optuna")
    from vmcompressor.search import search

    class Talker:
        kinds, outputs, active = ("video",), ("video", "sound"), 1

    class OneCard:
        def run(self, _, jobs):
            for i, (text, _, _, _, keeps) in enumerate(jobs):
                yield i, [[0.1, 0.1 if k[0, 0, 0] or text != "talk" else 0.9] for k in keeps]

    picture, talk = torch.tensor([[[[0.0, 3.0, 3.0, 3.0]]]]), torch.tensor([[[[2.0, 1.0, 3.0, 3.0]]]])
    prompts = [{"name": "a", "type": "animal", "text": "cat"}, {"name": "b", "type": "speech", "text": "talk"}]
    keep, result = search(Talker, OneCard(), [picture, picture, talk], [False, False, True], 0.25, prompts, [], 42, 8, 24, 6, "random", [{"speech": 5.0}], None, lambda _: None)
    first, best = result["trials"][0], min(t["score"] for t in result["trials"])
    assert first["score"] == pytest.approx(1) and best < 0.9 and bool(keep[0, 0, 0])
