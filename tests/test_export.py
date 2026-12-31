"""Export of a tiny checkpoint in the layout of MAGI-2 (QTIP)."""
import json
import struct

import pytest
import torch

from vmcompressor import export
from vmcompressor.models.magi2 import Magi2, experts_per_layer


def write(path, tensors):
    header, at, data = {"__metadata__": {"format": "pt"}}, 0, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}
        at, data = at + len(raw), data + raw
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


@pytest.fixture
def source(tmp_path):
    folder, total, index = tmp_path / "src", 16 * 32, {}
    folder.mkdir()
    for layer in (2, 3):
        p, rows = f"block.layers.{layer}.mlp.", bytes(i % 251 for i in range(total * 4))
        quant = json.dumps({"format": "qtip_tcq_2bit", "num_experts": total}).encode()
        shard = {p + "pre_norm.weight": ("U8", [5], b"other"), p + "moe_mlp.router.weight": ("F32", [total, 1], rows), p + "moe_mlp.router.expert_bias": ("F32", [total], rows)}
        for w in ("W_down", "W_gate_up"):
            shard |= {f"{p}moe_mlp.{w}.weight": ("U8", [total, 2, 2], rows), f"{p}moe_mlp.{w}.comfy_quant": ("U8", [len(quant)], quant),
                      f"{p}moe_mlp.{w}.weight_codebook_qtip": ("U8", [4], b"code")}
        write(folder / f"{layer}.safetensors", shard)
        index |= dict.fromkeys(shard, f"{layer}.safetensors")
    (folder / export.INDEX).write_text(json.dumps({"weight_map": index}))
    keep = torch.rand(2, 16, 32).argsort(-1) < 24
    keep[1] = torch.arange(32) < 20  # layers may lose different numbers
    return folder, keep


def test_export_copies_only_the_kept_rows(source, tmp_path):
    src, keep = source
    out = tmp_path / "out"
    before, after = Magi2.export({"checkpoint": str(src)}, keep, out, {"note": "x"})
    assert after < before and experts_per_layer(src) == {2: 32, 3: 32} and experts_per_layer(out) == {2: 24, 3: 20}
    for i, layer in enumerate((2, 3)):
        rows = keep[i].flatten().nonzero().flatten().tolist()
        p = f"block.layers.{layer}.mlp."
        for name in ("moe_mlp.router.weight", "moe_mlp.W_down.weight"):
            old, new = (export.read_bytes(f / f"{layer}.safetensors", p + name) for f in (src, out))
            assert new == b"".join(old[r * 4 : r * 4 + 4] for r in rows)
        assert export.read_bytes(out / f"{layer}.safetensors", p + "pre_norm.weight") == b"other"
        assert json.loads(export.read_bytes(out / f"{layer}.safetensors", p + "moe_mlp.W_down.comfy_quant"))["num_experts"] == len(rows)


def test_export_goes_on_and_protects_other_folders(source, tmp_path):
    src, keep = source
    out = tmp_path / "out"
    Magi2.export({"checkpoint": str(src)}, keep, out, {})
    whole = (out / "3.safetensors").read_bytes()
    (out / "3.safetensors").unlink()
    Magi2.export({"checkpoint": str(src)}, keep, out, {})
    assert (out / "3.safetensors").read_bytes() == whole
    with pytest.raises(ValueError, match="another export"):
        Magi2.export({"checkpoint": str(src)}, keep.flip(-1), out, {})
    with pytest.raises(ValueError, match="not empty|another folder"):
        Magi2.export({"checkpoint": str(src)}, keep, src, {})
    with pytest.raises(ValueError, match="is different"):
        Magi2.export({"checkpoint": str(src)}, keep[:1], tmp_path / "x", {})


def test_comfyui_fits_only_the_smaller_model(source, tmp_path, monkeypatch):
    import sys
    import types

    from vmcompressor.comfyui import magi2 as comfyui

    src, keep = source
    out = tmp_path / "out"
    Magi2.export({"checkpoint": str(src)}, keep, out, {})

    class Magi2Transformer:
        def __init__(self):
            def layer():
                router = types.SimpleNamespace(weight=torch.nn.Parameter(torch.empty(512, 1)), expert_bias=torch.empty(512))
                moe = types.SimpleNamespace(num_experts=32, router=router, W_gate_up=torch.empty(512, 2), W_down=torch.empty(512, 2))
                return types.SimpleNamespace(mlp=types.SimpleNamespace(moe_mlp=moe))
            self.block = types.SimpleNamespace(layers={2: layer(), 3: layer()})

    transformer = types.ModuleType("fake.native.transformer")
    transformer.Magi2Transformer = Magi2Transformer
    for name, module in {"fake": types.ModuleType("fake"), "fake.native": types.ModuleType("fake.native"), "fake.native.transformer": transformer}.items():
        monkeypatch.setitem(sys.modules, name, module)
    pipeline = types.SimpleNamespace(__package__="fake", sample_latents=lambda bundle: Magi2Transformer().block.layers)
    comfyui.support(pipeline)
    comfyui.support(pipeline)  # a second time changes nothing
    small, full = pipeline.sample_latents({"model_path": out}), pipeline.sample_latents({"model_path": src})
    assert [small[i].mlp.moe_mlp.num_experts for i in (2, 3)] == [24, 20] and small[3].mlp.moe_mlp.W_down.shape == (320, 2)
    assert [full[i].mlp.moe_mlp.num_experts for i in (2, 3)] == [32, 32] and full[2].mlp.moe_mlp.router.weight.shape == (512, 1)


def test_export_in_pieces_gives_the_same_files(source, tmp_path, monkeypatch):
    import shutil

    from vmcompressor.models import magi2

    src, keep = source
    Magi2.export({"checkpoint": str(src)}, keep, tmp_path / "whole", {})
    index = json.loads((src / export.INDEX).read_text())
    remote, pieces = tmp_path / "remote", tmp_path / "pieces"
    shutil.copytree(src, remote)
    pieces.mkdir()
    size = sum(f.stat().st_size for f in src.glob("*.safetensors"))
    (pieces / export.INDEX).write_text(json.dumps({**index, "metadata": {"total_size": size}}))
    monkeypatch.setattr(magi2, "FULL", 32)
    monkeypatch.setattr(magi2, "range", lambda *a: [2, 3], raising=False)
    
    def fetch(name):
        shutil.copy2(remote / name, pieces / name)
        return pieces / name

    Magi2.export({"checkpoint": str(pieces)}, keep, tmp_path / "small", {}, fetch=fetch)
    assert not list(pieces.glob("*.safetensors"))  # every piece is deleted after use
    for f in (tmp_path / "whole").glob("*.safetensors"):
        assert f.read_bytes() == (tmp_path / "small" / f.name).read_bytes()


def test_comfyui_node_uses_the_other_pack(monkeypatch):
    import sys
    import types

    from vmcompressor.comfyui import NODE_CLASS_MAPPINGS

    node, installed = NODE_CLASS_MAPPINGS["VMCompressorLoadMagi2"], {}
    monkeypatch.setitem(sys.modules, "nodes", types.SimpleNamespace(NODE_CLASS_MAPPINGS=installed))
    assert "Install MAGI-2-ComfyUI" in node.INPUT_TYPES()["required"]["model"][0][0]

    class Theirs:
        INPUT_TYPES = staticmethod(lambda: {"required": {"model": (["small"],), "ram_gb": ("FLOAT",), "other": ("INT",)}})

        def load(self, model, ram_gb):
            return model, ram_gb

    installed["MAGI2LoadModel"] = Theirs
    monkeypatch.setattr(node, "prepare", staticmethod(lambda n: None))
    assert list(node.INPUT_TYPES()["required"]) == ["model", "ram_gb"]
    assert node.VALIDATE_INPUTS("small") is True and "setup_magi2_lite.py" in node.VALIDATE_INPUTS("gone")
    assert getattr(node(), node.FUNCTION)(model="small", ram_gb=1.0) == ("small", 1.0)
