import os

import pytest
import torch

from fbt_kv.attention import Attention, dense_far_reference


@pytest.fixture
def cuda():
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available():
        pytest.skip("CUDA differential tests require a Slurm GPU allocation")
    pytest.importorskip("flash_attn")
    return torch.device("cuda")


@pytest.mark.cuda
@pytest.mark.parametrize("length,window", [(11, 4), (263, 256)])
def test_flash_attention_matches_reference(cuda, length, window):
    generator = torch.Generator(device=cuda).manual_seed(7)
    q = torch.randn(2, length, 15, 64, generator=generator, device=cuda, dtype=torch.bfloat16)
    k, v = [torch.randn(2, length, 5, 64, generator=generator, device=cuda, dtype=q.dtype) for _ in range(2)]
    reference = Attention("dense", "far_direct")
    dense, _ = reference(q, k, v, causal=True)
    local, _ = reference(q, k, v, causal=True, window=window)
    expected = dense_far_reference(q, k, v, window)
    with torch.no_grad():
        for method in ("far_direct", "near_subtract"):
            flash = Attention("flash_attn2", method)
            ordinary, far = flash(q, k, v, causal=True, far_window=window)
            flash_local, _ = flash(q, k, v, causal=True, window=window)
            torch.testing.assert_close(ordinary.float(), dense.float(), atol=.008, rtol=.008)
            torch.testing.assert_close(flash_local.float(), local.float(), atol=.008, rtol=.008)
            assert far[:, :window - 1].count_nonzero() == 0
            active = expected[:, window - 1:]
            delta = far[:, window - 1:].float() - active
            relative_rms = (delta.square().mean() / active.square().mean()).sqrt()
            low_mass = active.square().mean(dim=-1).sqrt() < 1e-3
            print(f"{method} T={length}, W={window}: max={delta.abs().max().item():.5g}, "
                  f"relative RMS={relative_rms.item():.5g}, low-norm heads={low_mass.sum().item()}")
            if method == "far_direct":
                assert relative_rms < 0.014
            torch.testing.assert_close(far.float(), expected, atol=.016, rtol=.012)
            _, single = flash(q[:, -1:], k, v, causal=False, far_window=window)
            torch.testing.assert_close(single.float(), expected[:, -1:], atol=.016, rtol=.012)
