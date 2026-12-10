import pytest
import torch

from fbt_kv.attention import Attention, dense_far_reference


def test_window_includes_current_and_gqa_groups():
    q = torch.zeros(1, 10, 6, 8, dtype=torch.float64)
    k = torch.zeros(1, 10, 2, 8, dtype=torch.float64)
    v = torch.stack([torch.arange(10), 100 + torch.arange(10)], dim=1)
    v = v[None, :, :, None].expand_as(k).to(k.dtype)
    attention = Attention("dense", "far_direct")
    output, _ = attention(q, k, v, causal=True, window=4)
    for i in range(10):
        expected = (max(0, i - 3) + i) / 2
        torch.testing.assert_close(output[0, i, :3], torch.full_like(output[0, i, :3], expected))
        torch.testing.assert_close(output[0, i, 3:], torch.full_like(output[0, i, 3:], 100 + expected))
    long, _ = attention(q, k, v, causal=True, window=18)
    full, _ = attention(q, k, v, causal=True)
    torch.testing.assert_close(long, full, atol=0, rtol=0)


@pytest.mark.parametrize("window", [1, 2, 4, 20])
@pytest.mark.parametrize("method", ["far_direct", "near_subtract"])
def test_full_normalized_far_and_single_query(window, method):
    g = torch.Generator().manual_seed(7)
    q = torch.randn(2, 11, 6, 8, generator=g, dtype=torch.float64)
    k, v = [torch.randn(2, 11, 2, 8, generator=g, dtype=q.dtype) for _ in range(2)]
    attention = Attention("dense", method)
    full, far = attention(q, k, v, causal=True, far_window=window)
    ref = dense_far_reference(q, k, v, window)
    torch.testing.assert_close(far, ref, rtol=1e-12, atol=1e-12)
    full_ref, _ = attention(q, k, v, causal=True)
    torch.testing.assert_close(full, full_ref, rtol=0, atol=0)
    assert far[:, :window - 1].count_nonzero() == 0
    if window <= q.size(1):
        assert far[:, window - 1].count_nonzero() > 0
    for i in range(q.size(1)):
        ordinary, delayed = attention(q[:, i:i + 1], k[:, :i + 1], v[:, :i + 1],
                                      causal=False, far_window=window)
        torch.testing.assert_close(ordinary, full[:, i:i + 1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(delayed, ref[:, i:i + 1], rtol=1e-12, atol=1e-12)


def test_tiny_far_mass_keeps_full_denominator():
    q = torch.ones(1, 5, 3, 8, dtype=torch.float64)
    k = torch.full((1, 5, 1, 8), 3.0, dtype=q.dtype)
    k[:, 0] = -3
    v = torch.ones_like(k)
    full, far = Attention("dense", "far_direct")(q, k, v, causal=True, far_window=4)
    assert 0 < far[0, 3, 0, 0] < 1e-6
    torch.testing.assert_close(full, torch.ones_like(full))
