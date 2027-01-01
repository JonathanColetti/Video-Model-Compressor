"""Write a smaller checkpoint: copy a sharded safetensors folder and leave out the rows of the removed experts.
Weights are copied byte for byte, nothing is quantized again. The source is only read."""
from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path
from typing import Callable

INDEX = "model.safetensors.index.json"
BLOCK = 64 * 2**20


def read_header(path: Path) -> tuple[dict, dict, int]:
    """(tensors, metadata, position of the first tensor)"""
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        tensors = json.loads(f.read(size))
    return tensors, tensors.pop("__metadata__", {}), 8 + size


def read_bytes(path: Path, name: str) -> bytes:
    tensors, _, start = read_header(path)
    a, b = tensors[name]["data_offsets"]
    with path.open("rb") as f:
        f.seek(start + a)
        return f.read(b - a)


def _runs(rows: list[int]) -> list[tuple[int, int]]:
    """[0, 1, 2, 5] -> [(0, 3), (5, 6)]"""
    out: list[list[int]] = []
    for r in rows:
        if out and out[-1][1] == r:
            out[-1][1] = r + 1
        else:
            out.append([r, r + 1])
    return [(a, b) for a, b in out]


def _copy(src, dst, start: int, size: int) -> None:
    src.seek(start)
    while size:
        block = src.read(min(size, BLOCK))
        if not block:
            raise OSError("the source file ended too early")
        dst.write(block)
        size -= len(block)


def write_shard(src: Path, dst: Path, rows_of: Callable[[str], list[int] | None], replace: dict[str, bytes], note: dict[str, str]) -> None:
    tensors, meta, start = read_header(src)
    header, plan, at = {"__metadata__": {**meta, **note}}, [], 0
    for name, info in sorted(tensors.items(), key=lambda x: x[1]["data_offsets"]):
        (a, b), shape, rows = info["data_offsets"], list(info["shape"]), rows_of(name)
        if name in replace:
            parts, size, shape = replace[name], len(replace[name]), [len(replace[name])]
        elif rows is None:
            parts, size = [(start + a, b - a)], b - a
        else:
            if not rows or (b - a) % shape[0] or rows[-1] >= shape[0]:
                raise ValueError(f"{name}: {shape} does not have one row per expert")
            row = (b - a) // shape[0]
            parts, size, shape = [(start + a + x * row, (y - x) * row) for x, y in _runs(rows)], len(rows) * row, [len(rows), *shape[1:]]
        header[name] = {"dtype": info["dtype"], "shape": shape, "data_offsets": [at, at + size]}
        plan.append(parts)
        at += size
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    part = dst.with_name(dst.name + ".part")
    with src.open("rb") as f, part.open("wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for parts in plan:
            if isinstance(parts, bytes):
                out.write(parts)
                continue
            for position, size in parts:
                _copy(f, out, position, size)
        out.flush()
        os.fsync(out.fileno())
    part.replace(dst)


def write_checkpoint(src: Path, dst: Path, rows_of: Callable[[str], list[int] | None], replace: Callable[[Path], dict[str, bytes]],
                     note: dict[str, str], about: dict, fetch: Callable[[str], Path] | None = None) -> tuple[int, int]:
    """Returns the size before and after, in bytes. Shards that were finished earlier are kept.
    `fetch` gets one shard of a source that is not on the disk yet. It is deleted after use."""
    index = json.loads((src / INDEX).read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    dst.mkdir(parents=True, exist_ok=True)
    if dst.resolve() == src.resolve():
        raise ValueError("Choose another folder than the source")
    record = dst / "vmcompressor.json"
    if record.is_file():
        if json.loads(record.read_text(encoding="utf-8")) != about:
            raise ValueError(f"{dst} holds another export: use a new folder")
    elif any(dst.iterdir()):
        raise ValueError(f"{dst} is not empty")
    else:
        record.write_text(json.dumps(about), encoding="utf-8")
    if fetch and not index.get("metadata", {}).get("total_size"):
        raise ValueError(f"{src / INDEX} does not say how large the model is")
    before = index["metadata"]["total_size"] if fetch else sum((src / s).stat().st_size for s in shards)
    done = sum((dst / s).stat().st_size for s in shards if (dst / s).is_file())
    need = int(before * about["kept"]) + 2**30 - done  # a little more than the result
    if shutil.disk_usage(dst).free < need:
        raise ValueError(f"Not enough space in {dst}: about {need / 1e9:.0f} GB needed")
    total = 0
    for i, shard in enumerate(shards, 1):
        if not (dst / shard).is_file():
            print(f"[{i}/{len(shards)}] {shard}", flush=True)
            piece = fetch(shard) if fetch else src / shard
            try:
                write_shard(piece, dst / shard, rows_of, replace(piece), note)
            finally:
                if fetch:
                    piece.unlink()
        total += sum(t["data_offsets"][1] - t["data_offsets"][0] for t in read_header(dst / shard)[0].values())
    index["metadata"] = {**index.get("metadata", {}), "total_size": total}
    (dst / INDEX).write_text(json.dumps(index, indent=1), encoding="utf-8")  # last: without it the folder is not a model yet
    for extra in src.iterdir():
        if extra.is_file() and extra.name.lower().startswith(("license", "notice")):
            shutil.copy2(extra, dst / extra.name)
    return before, sum((dst / s).stat().st_size for s in shards)
