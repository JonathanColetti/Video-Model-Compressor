"""Store a matrix in 2, 3 or 4 bits per number, with trellis coding: the idea of QTIP (https://arxiv.org/abs/2406.11235),
written from scratch in plain PyTorch, so that it runs wherever PyTorch runs.

1. Mix the numbers of the matrix with each other (Hadamard), so that there are no outliers.
2. Every number is looked up in a fixed table of 4096 values, with the last 12 bits of the stream as its place. Only
   2, 3 or 4 of these bits are new, so a number costs 2, 3 or 4 bits and still has 4096 possible values.
3. The Viterbi algorithm finds the stream of bits that comes closest to the matrix."""
from __future__ import annotations

from functools import lru_cache

import torch

WINDOW = 12  # bits that decide one number
LENGTH = 256  # numbers per stream
MIX = 128  # numbers that are mixed with each other
PARTS = ("codes", "scale")
BYTES = {bits: (WINDOW - bits + LENGTH * bits + 7) // 8 for bits in (2, 3, 4)}  # per stream


def _hash(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Shuffles the numbers below 2**bits. No random generator: files must unpack the same way on every computer, for ever."""
    top = 2**bits - 1
    for factor, add in ((0x9E3779B1, 0x7F4A7C15), (0x85EBCA77, 0x2545F491), (0xC2B2AE3D, 0x27D4EB2F)):
        x = (x * factor + add) & top
        x = x ^ (x >> (bits // 2))
    return x


@lru_cache(maxsize=None)
def _table(device: str) -> torch.Tensor:
    place = (_hash(torch.arange(2**WINDOW), WINDOW).double() + 0.5) / 2**WINDOW
    return torch.special.ndtri(place).float().to(device)  # as many small and large values as in a normal distribution


@lru_cache(maxsize=None)
def _mixer(device: str) -> torch.Tensor:
    h = torch.ones(1, 1)
    while len(h) < MIX:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return (h / MIX**0.5).to(device)


@lru_cache(maxsize=None)
def _signs(n: int, device: str) -> torch.Tensor:
    return (1.0 - 2.0 * (_hash(torch.arange(n) + 77, 24) >> 11 & 1)).to(device)


def _mix(x: torch.Tensor) -> torch.Tensor:
    return (x.unflatten(-1, (-1, MIX)) @ _mixer(str(x.device))).flatten(-2)


def _viterbi(x: torch.Tensor, bits: int) -> torch.Tensor:
    """[streams, LENGTH] numbers -> the state (the last 12 bits) at every number"""
    table, n, before = _table(str(x.device)), len(x), 2 ** (WINDOW - bits)
    came_from = torch.empty(LENGTH, n, before, dtype=torch.uint8, device=x.device)
    cost = (x[:, :1] - table) ** 2
    for t in range(1, LENGTH):
        least, which = cost.view(n, 2**bits, before).min(1)  # the states that lead to the same next states
        came_from[t] = which
        cost = least.repeat_interleave(2**bits, 1).add_((x[:, t:t + 1] - table) ** 2)
    state, rows = cost.argmin(1), torch.arange(n, device=x.device)
    states = torch.empty(n, LENGTH, dtype=torch.long, device=x.device)
    for t in range(LENGTH - 1, -1, -1):
        states[:, t] = state
        if t:
            shared = state >> bits
            state = shared | came_from[t][rows, shared].long() << (WINDOW - bits)
    return states


def _pack(states: torch.Tensor, bits: int) -> torch.Tensor:
    first = states[:, :1] >> torch.arange(WINDOW - 1, bits - 1, -1, device=states.device) & 1
    new = (states[..., None] >> torch.arange(bits - 1, -1, -1, device=states.device) & 1).flatten(1)
    stream = torch.nn.functional.pad(torch.cat([first, new], 1), (0, BYTES[bits] * 8 - first.shape[1] - new.shape[1]))
    return (stream.unflatten(1, (-1, 8)) << torch.arange(7, -1, -1, device=states.device)).sum(-1).to(torch.uint8)


def _unpack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    start = torch.arange(LENGTH, device=codes.device) * bits
    a, b, c = (codes[:, (start // 8 + i).clamp_max(codes.shape[1] - 1)].int() for i in range(3))
    return (a << 16 | b << 8 | c) >> (24 - WINDOW - start % 8) & (2**WINDOW - 1)


def quantize(x: torch.Tensor, bits: int, batch: int = 2048) -> dict[str, torch.Tensor]:
    """``x`` [rows, columns], both a multiple of 128. Returns the PARTS, to be saved as `name.part`."""
    if bits not in BYTES:
        raise ValueError(f"bits has to be one of {', '.join(map(str, BYTES))}")
    if x.ndim != 2 or x.shape[0] % MIX or x.shape[1] % MIX or x.numel() % LENGTH:
        raise ValueError(f"The sides have to be multiples of {MIX}, not {tuple(x.shape)}")
    device = str(x.device)
    rows, columns = (_signs(n, device) for n in x.shape)
    mixed = _mix((_mix(x.float() * columns)).T * rows).T
    size = mixed.square().mean(1, keepdim=True).sqrt().clamp_min(1e-20)
    states = torch.cat([_viterbi(part, bits) for part in (mixed / size).reshape(-1, LENGTH).split(batch)])
    found = _table(device)[states].view_as(mixed)
    scale = (found * mixed).sum(1) / found.square().sum(1).clamp_min(1e-20)
    return {"codes": _pack(states, bits), "scale": scale}


def dequantize(parts: dict[str, torch.Tensor], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    codes, scale = parts["codes"], parts["scale"]
    device, bits = str(codes.device), {size: bits for bits, size in BYTES.items()}[codes.shape[1]]
    mixed = _table(device)[_unpack(codes, bits)].view(len(scale), -1) * scale.float()[:, None]
    rows, columns = (_signs(n, device) for n in mixed.shape)
    return (_mix((_mix(mixed.T) * rows).T) * columns).to(dtype)
