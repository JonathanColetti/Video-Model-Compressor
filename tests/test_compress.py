import pytest
import torch

from vmcompressor import compress


@pytest.mark.parametrize("bits, most", [(2, 0.28), (3, 0.15), (4, 0.08)])
def test_close_to_the_original(bits, most):
    """In theory nothing can do better than 0.25, 0.125 and 0.0625 on random numbers."""
    x = torch.randn(128, 256, generator=torch.Generator().manual_seed(0)) * 0.02
    x[3, 5] = 1.0  # an outlier
    parts = compress.quantize(x, bits)
    back = compress.dequantize(parts, torch.float32)
    assert back.shape == x.shape and float((back - x).norm() / x.norm()) < most
    assert set(parts) == set(compress.PARTS) and parts["codes"].nbytes * 8 / x.numel() < bits + 0.07


def test_bits_survive_the_packing():
    for bits in compress.BYTES:
        x = torch.randn(9, 256, generator=torch.Generator().manual_seed(bits))
        states = compress._viterbi(x, bits)
        assert torch.equal(compress._unpack(compress._pack(states, bits), bits), states.int())


def test_files_unpack_the_same_for_ever():
    """If this fails, models that people have already downloaded turn into noise."""
    codes = (torch.arange(128 * compress.BYTES[2]) * 37 % 251).to(torch.uint8).view(128, -1)
    back = compress.dequantize({"codes": codes, "scale": torch.linspace(0.5, 2, 128)}, torch.float32)
    assert sorted(compress._hash(torch.arange(4096), 12).tolist()) == list(range(4096))
    assert back[[0, 5, 127], [0, 100, 255]].tolist() == pytest.approx(KNOWN, abs=1e-4)


def test_wrong_input():
    with pytest.raises(ValueError):
        compress.quantize(torch.zeros(128, 100), 4)
    with pytest.raises(ValueError):
        compress.quantize(torch.zeros(128, 256), 5)
    assert float(compress.dequantize(compress.quantize(torch.zeros(128, 256), 2)).abs().max()) < 1e-6


KNOWN = [-2.12601, 0.63949, -1.35164]
