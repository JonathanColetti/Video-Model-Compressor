import pytest
import torch

from vmcompressor import compress


@pytest.mark.parametrize("bits, most", [(2, 0.40), (3, 0.21), (4, 0.11)])
def test_more_bits_lose_less(bits, most):
    x = torch.randn(3, 8, 128, generator=torch.Generator().manual_seed(0)) * 0.02
    parts = compress.quantize(x, bits)
    back = compress.dequantize(parts, torch.float32)
    assert back.shape == x.shape and float((back - x).norm() / x.norm()) < most
    assert sum(p.nbytes for n, p in parts.items() if n.startswith("codes")) == x.numel() * bits // 8
    one = compress.dequantize({k: v[1] for k, v in parts.items()}, torch.float32)
    assert torch.equal(one, back[1])  # one expert can be unpacked by itself


def test_equal_numbers_and_wrong_input():
    x = torch.full((2, 64), 0.5)
    assert torch.allclose(compress.dequantize(compress.quantize(x, 4), torch.float32), x)
    with pytest.raises(ValueError):
        compress.quantize(torch.zeros(2, 65), 4)
    with pytest.raises(ValueError):
        compress.quantize(x, 5)
