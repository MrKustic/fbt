import pytest
import torch

from fbt_kv.feedback import shift

MODES = ["e0", "e1", "e2", "e3", "e4"]


def tokens():
    return torch.randint(0, 128, (2, 11), generator=torch.Generator().manual_seed(7))


def replay(model, ids):
    state = model.init_decode_state(ids.size(0), ids.size(1) + 2)
    result = []
    original = state.stats()["allocated_kv_storage_bytes"]
    for t in range(ids.size(1)):
        logits, _ = model.decode_step(ids[:, t:t + 1], state)
        result.append(logits)
        assert state.position == t + 1
        stats = state.stats()
        assert stats["allocated_kv_storage_bytes"] == original
        for i, cache in enumerate(state.layers):
            assert cache.key.size(2) == model.config.num_key_value_heads
            assert stats["cache_length_by_layer"][i] == (min(model.window, t + 1) if cache.local else t + 1)
    return torch.stack(result, dim=1), state


@pytest.mark.parametrize("exp", MODES)
@pytest.mark.parametrize("window", [2, 4])
def test_exact_and_parallel_cache_match(model_factory, exp, window):
    model = model_factory(exp, window)
    ids = tokens()
    actual, step_state = replay(model, ids)
    expected = model.parallel_forward(ids, K=ids.size(1)).logits
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=3e-6)
    for k in (1, 2, 3):
        prefix = model.parallel_forward(ids, K=k).logits[:, :k]
        torch.testing.assert_close(actual[:, :k], prefix, atol=3e-7, rtol=3e-6)
    last, state = model.prefill_parallel(ids, K=ids.size(1), max_context=ids.size(1) + 2)
    torch.testing.assert_close(last, expected[:, -1], atol=3e-7, rtol=3e-6)
    assert state.stats() == step_state.stats()
    if state.carry is not None:
        torch.testing.assert_close(state.carry, step_state.carry, atol=3e-7, rtol=3e-6)
        assert state.carry.shape == ((2, 8) if exp == "e4" else (2, 2, 8))
    for a, b in zip(state.layers, step_state.layers):
        size = min(state.position, a.capacity)
        assert a.key.untyped_storage().nbytes() == a.key.numel() * a.key.element_size()
        assert a.key.data_ptr() != b.key.data_ptr()
        torch.testing.assert_close(a.key[:, :size], b.key[:, :size], atol=3e-7, rtol=3e-6)
        torch.testing.assert_close(a.value[:, :size], b.value[:, :size], atol=3e-7, rtol=3e-6)
    a, _ = model.decode_step(ids[:, :1], state)
    b, _ = model.decode_step(ids[:, :1], step_state)
    torch.testing.assert_close(a, b, atol=3e-7, rtol=3e-6)


@pytest.mark.parametrize("exp", ["e2", "e3", "e4"])
def test_suffix_and_batch_causality(model_factory, exp):
    model = model_factory(exp)
    ids = tokens()
    changed = ids.clone()
    changed[0, 6:] = (changed[0, 6:] + 1) % model.config.vocab_size
    changed[1] = (changed[1] + 1) % model.config.vocab_size
    for k in (1, 2, 3):
        original = model.parallel_forward(ids, K=k, collect_raw=True)
        other = model.parallel_forward(changed, K=k, collect_raw=True)
        torch.testing.assert_close(original.logits[0, :6], other.logits[0, :6], rtol=0, atol=0)
        for a, b in zip(original.raw, other.raw):
            torch.testing.assert_close(a[0, :6], b[0, :6], rtol=0, atol=0)
    a, _ = replay(model, ids)
    b, _ = replay(model, changed)
    c, _ = replay(model, ids[:1])
    torch.testing.assert_close(a[0, :6], b[0, :6], rtol=0, atol=0)
    torch.testing.assert_close(a[:1], c, rtol=3e-6, atol=3e-7)
    last, state = model.prefill_exact(ids[:, :-1], ids.size(1))
    torch.testing.assert_close(last, a[:, -2])
    continued, state = model.decode_step(ids[:, -1:], state)
    torch.testing.assert_close(continued, a[:, -1])


@pytest.mark.parametrize("exp", ["e2", "e3", "e4"])
def test_first_pass_and_zero_gate_match_e1(model_factory, exp):
    model, e1 = model_factory(exp), model_factory("e1")
    ids = tokens()
    reference = e1.parallel_forward(ids).logits
    torch.testing.assert_close(model.parallel_forward(ids, collect_raw=True).logits, reference, rtol=0, atol=0)
    with torch.no_grad():
        for gate in model.feedback.gates.values():
            gate.zero_()
    torch.testing.assert_close(model.parallel_forward(ids, K=3).logits, reference, rtol=0, atol=0)


def test_mapping_shift_and_far_first_injection(model_factory):
    model = model_factory("e3")
    with torch.no_grad():
        for p in model.feedback.up.values():
            p.weight.zero_()
            p.weight[0, 0] = 2
        for gate in model.feedback.gates.values():
            gate.fill_(1)
    assert model.feedback.receivers == {0: 0, 2: 1}
    carry = torch.zeros(1, 4, 2, 8)
    carry[0, 0, 0, 0], carry[0, 0, 1, 0], carry[0, -1, 0, 0] = 2, 7, 42
    hidden = torch.zeros(1, 4, 48)
    shifted = shift(carry)
    for layer, value in ((0, 4), (2, 14), (1, 0), (3, 0)):
        expected = torch.tensor([0.0, value, 0.0, 0.0])
        torch.testing.assert_close(model.feedback.inject(layer, hidden, shifted)[0, :, 0], expected)
    ids = tokens()
    a = model.parallel_forward(ids, K=3, collect_raw=True)
    b = model_factory("e1").parallel_forward(ids)
    assert all(raw[:, :3].count_nonzero() == 0 for raw in a.raw)
    assert all(raw[:, 3].count_nonzero() > 0 for raw in a.raw)
    torch.testing.assert_close(a.logits[:, :4], b.logits[:, :4], atol=0, rtol=0)
    assert (a.logits[:, 4] - b.logits[:, 4]).abs().max() > 1e-5


@pytest.mark.parametrize("exp", ["e2", "e3", "e4"])
@pytest.mark.parametrize("k", [2, 3])
def test_gradient_pass_through_detached_raw(model_factory, exp, k):
    model = model_factory(exp)
    ids = tokens()
    raw = model._prepare(ids, k)
    assert all(not t.requires_grad for t in raw)
    loss, _ = model(ids[:, :-1], ids[:, 1:], torch.ones_like(ids[:, 1:], dtype=torch.bool), K=k)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        if name.startswith("feedback.") or name == "llama.model.layers.1.self_attn.v_proj.weight":
            assert parameter.grad.count_nonzero() > 0, name


def test_identical_e2_e3_feedback_initialization(model_factory):
    e2, e3 = model_factory("e2"), model_factory("e3")
    for a, b in zip(e2.feedback.parameters(), e3.feedback.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("experiment", ["e2", "e3", "e4"])
def test_bf16_preparation_does_not_pollute_grad_autocast_cache(model_factory, experiment):
    model = model_factory(experiment, model={"checkpoint_layers": True})
    ids = tokens()
    with torch.autocast("cpu", torch.bfloat16):
        loss, _ = model(ids[:, :-1], ids[:, 1:], torch.ones_like(ids[:, 1:], dtype=torch.bool), K=3)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        if name.startswith("feedback."):
            assert parameter.grad.count_nonzero() > 0, name
