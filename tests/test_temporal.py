import json
import os
import socket
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transformers import LlamaConfig, LlamaForCausalLM

from fbt_kv import pretrained, scratch_assets, temporal_assets
from fbt_kv.budget import budget_for, schedule_for
from fbt_kv.config import TEMPORAL_IDS, validate
from fbt_kv.evaluate import evaluate, load_inference_model
from fbt_kv.model import HybridFBT
from fbt_kv.packed import prepare_packed
from fbt_kv.temporal import TemporalModel
from fbt_kv.train import train, optimizer_for
from test_scratch135 import _fixture_corpus, _rows

ROOT = Path(__file__).resolve().parents[1]
SMALL = {**scratch_assets.ARCHITECTURE, "hidden_size": 24, "intermediate_size": 36,
         "num_hidden_layers": 3, "num_attention_heads": 3, "num_key_value_heads": 1,
         "head_dim": 8, "vocab_size": 128}


def config(variant="T6", *args):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "src/fbt_kv/conf")):
        return compose(config_name="temporal135", overrides=[f"experiment={variant.lower()}", *args])


def backbone(*args):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        return LlamaForCausalLM(LlamaConfig(**SMALL, attn_implementation="eager"))


def small(variant="T6", active=True, checkpoint=False):
    if variant == "T0":
        return HybridFBT(backbone(), global_layers_1based="all")
    model = TemporalModel(backbone(), variant, 2, checkpoint_layers=checkpoint)
    if active:
        with torch.no_grad():
            model.tr.r_b.fill_(.25)
    return model


@pytest.mark.parametrize("target,steps,effective", [(100000000, 762, 99876864), (200000000, 1525, 199884800),
                                                    (250000000, 1907, 249954304), (500000000, 3814, 499908608),
                                                    (999817216, 7628, 999817216)])
def test_budget(target, steps, effective):
    cfg = config().training
    cfg.target_input_tokens = target
    budget = budget_for(cfg)
    assert (budget.steps, budget.effective, budget.accumulation) == (steps, effective, 4)
    if steps == 1907:
        schedule = schedule_for(cfg, budget)
        assert (schedule.warmup, schedule.decay) == (58, 382)
    cfg.target_input_tokens = 1_000_000_000
    with pytest.raises(ValueError):
        budget_for(cfg).require(488192)


@pytest.mark.parametrize("variant", TEMPORAL_IDS)
def test_parity_and_config(variant):
    cfg = config(variant)
    validate(cfg)
    assert cfg.training.fixed_k == (1 if variant == "T0" else 4)
    model = small(variant, False)
    ids = torch.arange(12).reshape(2, 6)
    with torch.no_grad():
        ref = model.llama(ids, use_cache=False).logits
    for k in (1, 2, 4, 8):
        torch.testing.assert_close(model.parallel_forward(ids, k).logits, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(replay(model, ids), ref, atol=1e-5, rtol=1e-5)
    y = ids + 1
    ce = model(ids, y, torch.ones_like(ids, dtype=torch.bool), K=cfg.training.fixed_k)[0]
    torch.testing.assert_close(ce, torch.nn.functional.cross_entropy(ref.flatten(0, 1), y.flatten()))
    cfg.training.grad_passes = 7
    with pytest.raises(ValueError):
        validate(cfg)


def replay(model, ids):
    state = model.init_decode_state(len(ids), ids.size(1))
    return torch.stack([model.decode_step(token, state)[0] for token in ids.split(1, dim=1)], 1)


def test_nested_and_manual_correction():
    ids = torch.arange(10)[None]
    ref = small("T1").parallel_forward(ids, 4).logits
    for variant in ("T2", "T4", "T6"):
        torch.testing.assert_close(small(variant).parallel_forward(ids, 4).logits, ref)
    model = small()
    with torch.no_grad():
        model.tr.delta.copy_(torch.linspace(-1, 1, 72).reshape(3, 24))
        model.tr.matrix[0, 3] = 2.
        a = model.llama.model.embed_tokens(ids)
        b = torch.zeros_like(a)
        rope = model.llama.model.rotary_emb(a, ids)
        p = torch.zeros_like(a)
        for i, layer in enumerate(model.llama.model.layers):
            y, _ = model._attention_output(layer, a + .25 * b, rope, is_global=True, collect_raw=False)
            a, b = a + y, b + y
            z = layer.mlp(layer.post_attention_layernorm(a + .25 * b))
            a, b = a + z, b + z
            p += (y + z) * model.tr.delta[i]
        z = (b + p) @ (torch.eye(24) + model.tr.matrix).T
        expected = model.tr.gamma * z / (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        actual, carry = model.one_pass(ids, None, True)
        torch.testing.assert_close(actual, a)
        torch.testing.assert_close(carry, expected, atol=1e-6, rtol=1e-5)


def test_causal_reset_and_prefill():
    model = small().eval()
    ids = torch.arange(12).reshape(2, 6)
    with torch.no_grad():
        model.tr.delta.normal_()
        model.tr.matrix.normal_(std=.05)
    logits = model.parallel_forward(ids, 6).logits
    torch.testing.assert_close(logits, replay(model, ids), rtol=1e-5, atol=1e-5)
    other = ids.clone()
    other[0, 3:] += 20
    altered = model.parallel_forward(other, 6).logits
    torch.testing.assert_close(logits[0, :3], altered[0, :3])
    torch.testing.assert_close(logits[1], altered[1])
    last, state = model.prefill_parallel(ids[:, :5], 5, 6)
    torch.testing.assert_close(last, logits[:, 4])
    assert state.stats()["carry_bytes"] == 2 * 24 * 4
    assert state.stats()["cache_length_by_layer"] == [5] * 3
    token, _ = model.decode_step(ids[:, 5:], state)
    torch.testing.assert_close(token, logits[:, 5], atol=1e-5, rtol=1e-5)
    state.reset()
    assert state.carry is None
    torch.testing.assert_close(model.decode_step(ids[:, :1], state)[0], logits[:, 0], atol=1e-5, rtol=1e-5)
    model.intervention = "carry_off"
    torch.testing.assert_close(model.parallel_forward(ids, 4).logits, model.parallel_forward(ids, 1).logits)


@pytest.mark.parametrize("amp", [False, True])
def test_gradient_path_and_groups(amp):
    model = small(checkpoint=True)
    opt = optimizer_for(model, config().training, torch.device("cpu"))
    assert {g["label"] for g in opt.param_groups} == {"read_write", "gamma", "delta", "matrix", "backbone"}
    assert all(g["weight_decay"] == 0 for g in opt.param_groups if g["label"] != "backbone")
    ids = torch.arange(12).reshape(2, 6)
    passes = []
    original = model.one_pass

    def trace(*args, **kwargs):
        a, c = original(*args, **kwargs)
        passes.append((a.requires_grad, c is not None and c.requires_grad))
        return a, c

    model.one_pass = trace
    with torch.autocast("cpu", torch.bfloat16, enabled=amp):
        loss, _ = model(ids, ids + 1, torch.ones_like(ids, dtype=torch.bool), K=4)
    loss.backward()
    assert passes == [(False, False), (False, False), (True, True), (True, False)]
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.norm() > 0, name
    assert model.tr.s.grad[-1].abs() > 0
    opt.step()


def _mock_assets(mp):
    mp.setattr(scratch_assets, "ARCHITECTURE", SMALL)
    def assets(cfg):
        manifest = scratch_assets.verify_assets(cfg)
        manifest["sha256"]["model.safetensors"] = "fixture"
        return manifest
    mp.setattr(temporal_assets, "verify_temporal", assets)
    mp.setattr(temporal_assets, "load_base", backbone)
    mp.setattr(pretrained, "temporal_counts", lambda m, v: {"unique": sum(p.numel() for p in m.parameters())})


def make_data(tmp_path, mp):
    _mock_assets(mp)
    cfg, _ = _fixture_corpus(tmp_path)
    prepare_packed(cfg)
    return cfg


def toy(variant, source):
    cfg = config(variant, "training.device=cpu", "training.dtype=fp32", "training.seq_len=4",
                 "training.micro_batch_sequences=1", "training.world_size=1", "training.global_batch_sequences=2",
                 "training.target_input_tokens=16", "training.quick_dev_windows=1", "model.attention_backend=dense",
                 "training.checkpoint_fractions=[1.0]", "inference.dtype=fp32", "inference.length=4",
                 "inference.limit=2", "inference.batch_size=1")
    cfg.data = source.data
    cfg.assets.path = source.assets.path
    cfg.assets.revision = source.assets.revision
    return cfg


def test_cycle(tmp_path, monkeypatch):
    source = make_data(tmp_path, monkeypatch)
    for variant in TEMPORAL_IDS:
        cfg = toy(variant, source)
        directory = tmp_path / "runs" / variant / "seed42"
        cfg.out = str(directory)
        assert train(cfg, stop_after_steps=1)["status"] == "partial"
        cfg.training.resume = str(directory / "resume.pt")
        assert train(cfg)["status"] == "success"
        assert [r["optimizer_step"] for r in _rows(directory / "metrics.jsonl")] == [0, 1, 2]
        cfg.inference.checkpoint = str(directory / "equal_tokens.pt")
        cfg.inference.mode = "parallel"
        cfg.out = str(tmp_path / "direct" / variant)
        evaluate(cfg)
        from fbt_kv.temporal_eval import score_run
        destination = tmp_path / "eval" / variant / "seed42"
        assert not score_run(directory, destination, 2, 0)
        assert score_run(directory, destination, 2, float("inf"))
        files = {f: f.read_bytes() for f in destination.rglob("eval_examples.jsonl")}
        assert files and score_run(directory, destination, 2, float("inf"))
        assert files == {f: f.read_bytes() for f in destination.rglob("eval_examples.jsonl")}
        if variant == "T6":
            resumed = torch.load(directory / "resume.pt", weights_only=False)
            cfg.training.resume = None
            cfg.out = str(tmp_path / "full")
            train(cfg)
            full = torch.load(tmp_path / "full/resume.pt", weights_only=False)
            assert resumed["optimizer"]["param_groups"] == full["optimizer"]["param_groups"]
            torch.testing.assert_close(resumed["optimizer"]["state"], full["optimizer"]["state"], rtol=0, atol=0)
            for key in ("weights", "scheduler"):
                torch.testing.assert_close(resumed[key], full[key], rtol=0, atol=0)
            assert torch.equal(resumed["rng"][0]["torch"], full["rng"][0]["torch"])
            assert resumed["next_sample_index"] == full["next_sample_index"] == 4
            assert resumed["weights"]["tr.r_b"].norm() > 0
            assert resumed["weights"]["tr.matrix"].norm() > 0
            cfg.experiment = config("T2").experiment
            with pytest.raises(ValueError, match="variant"):
                load_inference_model(cfg)
    from fbt_kv.temporal_report import report
    report(tmp_path, tmp_path / "report")
    deltas = (tmp_path / "report/paired_deltas.csv").read_text()
    assert "T6-T2" in deltas and "exact_minus_parallel_K4" in deltas
    metrics = (tmp_path / "report/comparison.csv").read_text()
    assert "quick_dev_shift_from_step0" in metrics and "delta_off_K4" in metrics


def _gloo(rank, cfg, port):
    with pytest.MonkeyPatch.context() as mp:
        _mock_assets(mp)
        for key, value in dict(RANK=rank, LOCAL_RANK=rank, WORLD_SIZE=2, MASTER_ADDR="127.0.0.1",
                               MASTER_PORT=port).items():
            mp.setenv(key, str(value))
        torch.set_num_threads(1)
        train(cfg)


def test_two_rank(tmp_path, monkeypatch):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    cfg = toy("T6", make_data(tmp_path, monkeypatch))
    cfg.training.global_batch_sequences = 4
    cfg.training.target_input_tokens = 32
    cfg.training.micro_batch_sequences = 4
    cfg.out = str(tmp_path / "full")
    train(cfg)
    cfg.training.micro_batch_sequences = 1
    cfg.training.world_size = 2
    cfg.out = str(tmp_path / "distributed")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_gloo, args=(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), port), nprocs=2)
    a, b = [torch.load(tmp_path / tag / "equal_tokens.pt", weights_only=True) for tag in ("full", "distributed")]
    torch.testing.assert_close(a["weights"], b["weights"], atol=2e-6, rtol=1e-5)


@pytest.mark.pretrained
def test_offline_real():
    path = os.getenv("FBT_TR_ASSETS")
    if not path:
        pytest.skip("Set FBT_TR_ASSETS to the verified offline temporal135 directory")
    ids = torch.arange(6)[None]
    for variant in TEMPORAL_IDS:
        cfg = config(variant, "model.attention_backend=dense", f"assets.path={path}")
        model = pretrained.build_model(cfg)
        if variant == "T0":
            initial = model.initial_fingerprint
            with torch.no_grad():
                expected = model.llama(ids, use_cache=False).logits
        assert model.initial_fingerprint == initial
        for k in (1, 2, 4, 8):
            torch.testing.assert_close(model.parallel_forward(ids, k).logits, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(replay(model, ids), expected, atol=1e-4, rtol=1e-4)
        del model


def test_pinned_assets_fail_closed(tmp_path):
    cfg = config()
    cfg.assets.path = str(tmp_path / "assets")
    cfg.assets.tokenizer_source = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="prepare_model"):
        temporal_assets.verify_temporal(cfg.assets)
    source = tmp_path / "source"
    source.mkdir()
    for name in scratch_assets.FILES | {temporal_assets.WEIGHTS}:
        (source / name).write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        temporal_assets.prepare_temporal(cfg.assets, source)
    assert not Path(cfg.assets.path).exists()
    cfg.experiment.id = "T3"
    with pytest.raises(ValueError, match="Temporal"):
        validate(cfg)


def test_wrong_ids_and_corpus(tmp_path, monkeypatch):
    cfg = toy("T4", make_data(tmp_path, monkeypatch))
    cfg.data.fineweb_revision = "wrong"
    from fbt_kv.packed import verify_packed
    with pytest.raises(ValueError, match="revision"):
        verify_packed(cfg, temporal_assets.verify_temporal(cfg.assets))
    file = Path(cfg.assets.path) / "tokenizer_config.json"
    values = json.loads(file.read_text())
    values["eos_token"] = "<unk>"
    file.write_text(json.dumps(values))
    (file.parent / "special_tokens_map.json").unlink(missing_ok=True)
    with pytest.raises(ValueError, match="BPE"):
        scratch_assets._validate_tokenizer(file.parent)


def test_bf16_carry_storage_and_identity():
    ids = torch.arange(5)[None]
    baseline = small("T0").bfloat16().eval().parallel_forward(ids).logits
    for variant in ("T1", "T2", "T4", "T6"):
        model = small(variant, False).bfloat16().eval()
        actual, state = model.prefill_parallel(ids, 4, 6)
        assert state.stats()["carry_bytes"] == 2 * SMALL["hidden_size"]
        torch.testing.assert_close(actual.float(), baseline[:, -1].float(), atol=.02, rtol=.02)


def test_parameter_groups_and_channel_nesting():
    ids = torch.arange(6)[None]
    t2, t4, t6 = (small(name) for name in ("T2", "T4", "T6"))
    with torch.no_grad():
        t2.tr.matrix.normal_(std=.2)
        t6.tr.matrix.copy_(t2.tr.matrix)
        torch.testing.assert_close(t6.parallel_forward(ids, 4).logits, t2.parallel_forward(ids, 4).logits)
        t6.tr.matrix.zero_()
        t4.tr.delta.normal_()
        t6.tr.delta.copy_(t4.tr.delta)
        torch.testing.assert_close(t6.parallel_forward(ids, 4).logits, t4.parallel_forward(ids, 4).logits)
        t6.intervention = "delta_off"
        torch.testing.assert_close(t6.parallel_forward(ids, 4).logits, small("T1").parallel_forward(ids, 4).logits)
