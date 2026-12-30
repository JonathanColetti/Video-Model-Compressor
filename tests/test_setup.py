import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_starts_a_downloader_that_exists():
    setup = load(ROOT / "setup_magi2_lite.py")
    assert '"scripts" / "download_turbo.py"' in (ROOT / "setup_magi2_lite.py").read_text(encoding="utf-8")
    assert (setup.HERE / "scripts" / "download_turbo.py").is_file()


def test_downloader_finds_the_models_folder_of_comfyui(tmp_path):
    repo = tmp_path / "ComfyUI" / "custom_nodes" / "Video-Model-Compressor" / "scripts"
    repo.mkdir(parents=True)
    copy = repo / "download_turbo.py"
    copy.write_bytes((ROOT / "scripts" / "download_turbo.py").read_bytes())
    assert load(copy)._default_models_root() == (tmp_path / "ComfyUI" / "models").resolve()
