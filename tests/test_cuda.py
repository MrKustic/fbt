import os

import pytest
import torch

from fbt_kv.attention import Attention, dense_far_reference


@pytest.fixture
def cuda():
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available():
        if os.getenv("FBT_REQUIRE_CUDA") == "1":
            pytest.fail("Preflight requires CUDA inside a Slurm allocation")
        pytest.skip("CUDA differential tests require a Slurm GPU allocation")
    if os.getenv("FBT_REQUIRE_CUDA") == "1":
        __import__("flash_attn")
    else:
        pytest.importorskip("flash_attn")
    return torch.device("cuda")


@pytest.mark.cuda
@pytest.mark.parametrize("length,window", [(11, 4), (263, 256)])
@pytest.mark.parametrize("heads,kv_heads", [(15, 5), (9, 3)])
def test_flash_attention_matches_reference(cuda, length, window, heads, kv_heads):
    generator = torch.Generator(device=cuda).manual_seed(7)
    q = torch.randn(2, length, heads, 64, generator=generator, device=cuda, dtype=torch.bfloat16)
    k, v = [torch.randn(2, length, kv_heads, 64, generator=generator, device=cuda, dtype=q.dtype) for _ in range(2)]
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


@pytest.mark.cuda
@pytest.mark.pretrained
@pytest.mark.parametrize("experiment", ["e0", "e1", "e2", "e3", "e4"])
def test_real_model_short_training_and_cached_replay(cuda, experiment):
    if os.getenv("FBT_REAL_GPU") != "1":
        pytest.skip("Set FBT_REAL_GPU=1 for the one-step real SmolLM2 GPU smoke")
    path = os.getenv("FBT_MODEL_PATH")
    if not path:
        pytest.fail("FBT_MODEL_PATH is required for the real GPU smoke")
    if "A100" not in torch.cuda.get_device_name(cuda):
        pytest.fail("Preflight requires an NVIDIA A100")

    from conftest import tiny_config
    from fbt_kv.pretrained import build_model
    from fbt_kv.train import optimizer_for

    cfg = tiny_config(experiment, window=256, model={
        "tiny": False, "local_model_path": path, "gate_init": 0.001, "projection_init_std": 0.02,
        "global_layers_1based": "all" if experiment == "e0" else [8, 16, 24, 32],
        "feedback_rank": 128, "attention_backend": "flash_attn2", "checkpoint_layers": True,
        "loss_chunk_size": 64,
    })
    model = build_model(cfg).to(cuda)
    optimizer = optimizer_for(model, cfg.training, cuda)
    g = torch.Generator(device=cuda).manual_seed(411)
    ids = torch.randint(model.config.vocab_size, (1, 260), generator=g, device=cuda)
    x, y = ids[:, :-1], ids[:, 1:]
    sample_param = model.llama.model.layers[0].self_attn.q_proj.weight
    before = sample_param.detach().clone()
    model.train()
    with torch.autocast(cuda.type, torch.bfloat16):
        loss, _ = model(x, y, torch.ones_like(y, dtype=torch.bool), K=2)
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        if name.startswith("feedback."):
            assert parameter.grad.abs().max().item() > 0, name
    optimizer.step()
    assert not torch.equal(before, sample_param)
    del optimizer
    model.zero_grad(set_to_none=True)
    model = model.to(dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        if experiment in {"e0", "e1"}:
            sample = x[:, :29]
            parallel = model.parallel_forward(sample).logits
            state = model.init_decode_state(1, sample.size(1))
            rows = [model.decode_step(sample[:, i:i+1], state)[0] for i in range(sample.size(1))]
            exact = torch.stack(rows, dim=1)
            rms_error = (exact.float() - parallel.float()).square().mean().sqrt()
            reference_rms = parallel.float().square().mean().sqrt()
            print(f"{experiment} BF16 exact/parallel relative RMS {rms_error / reference_rms:.5f}")
            assert rms_error / reference_rms < 0.022
            if experiment == "e0":
                hf = model.llama(sample, use_cache=False).logits
                assert (hf.float() - parallel.float()).square().mean().sqrt() / reference_rms < 0.022
        elif experiment == "e3":
            _, state = model.prefill_exact(x[:, :257], 259)
            logits, state = model.decode_step(x[:, 257:258], state)
            assert torch.isfinite(logits).all()
            assert state.position == 258
            assert state.carry.abs().max().item() > 0
            stats = state.stats()
            assert stats["cache_length_by_layer"] == [258 if i % 8 == 7 else 256 for i in range(32)]
            assert stats["allocated_kv_storage_bytes"] == 2 * 2 * 5 * 64 * (4 * 259 + 28 * 256)
        else:
            logits, state = model.prefill_parallel(x[:, :20], 2, 24)
            assert torch.isfinite(logits).all() and state.carry is not None
    print(f"{experiment} real SmolLM2 one-step loss={loss.item():.5f}")


@pytest.mark.cuda
@pytest.mark.parametrize("experiment", ["e0", "e3", "e4"])
def test_scratch135_bf16_real_update(cuda, experiment):
    if os.getenv("FBT_REAL_S135_GPU") != "1":
        pytest.skip("Set FBT_REAL_S135_GPU=1 for one BF16 update at T=2048")
    path = os.getenv("FBT_S135_ASSETS")
    if not path:
        pytest.fail("Set FBT_S135_ASSETS to prepared scratch assets")
    from fbt_kv.pretrained import build_model
    from fbt_kv.train import optimizer_for
    from test_scratch135 import scratch_config

    cfg = scratch_config(experiment, f"assets.path={path}")
    model = build_model(cfg).to(cuda).train()
    optimizer = optimizer_for(model, cfg.training, cuda)
    ids = torch.randint(model.config.vocab_size, (1, 2049), device=cuda)
    inputs, labels = ids[:, :-1], ids[:, 1:]
    sample = model.llama.model.layers[0].self_attn.q_proj.weight
    before = sample.detach().clone()
    before_feedback = {name: p.detach().clone() for name, p in model.feedback.named_parameters()}
    torch.cuda.reset_peak_memory_stats(cuda)
    with torch.autocast(cuda.type, dtype=torch.bfloat16):
        loss, _ = model(inputs, labels, torch.ones_like(labels, dtype=torch.bool),
                        K=1 if experiment == "e0" else 2)
    assert torch.isfinite(loss)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    assert not torch.equal(before, sample)
    for name, p in model.feedback.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert not torch.equal(before_feedback[name], p), name
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert all(state["exp_avg"].dtype == torch.float32 for state in optimizer.state.values())
    torch.cuda.synchronize(cuda)
    print(f"{experiment} BF16 T=2048 loss={loss.item():.5f}, grad={grad.item():.5f}, "
          f"peak allocated={torch.cuda.max_memory_allocated(cuda)}, reserved={torch.cuda.max_memory_reserved(cuda)}")
