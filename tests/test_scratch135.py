import gc
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tokenizers import Tokenizer, models
from transformers import AutoModelForCausalLM, LlamaForCausalLM, PreTrainedTokenizerFast

from fbt_kv import scratch_assets
from fbt_kv.budget import budget_for, schedule_for
from fbt_kv.config import validate
from fbt_kv.data import rank_ids
from fbt_kv.evaluate import evaluate, greedy_ids, load_inference_model
from fbt_kv.packed import MANIFEST, PackedCorpus, document_split, prepare_packed, verify_packed
from fbt_kv.pretrained import build_model, load_e0_checkpoint
from fbt_kv.train import train

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REVISION = "0" * 40


def scratch_config(exp="e0", *overrides):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "src/fbt_kv/conf")):
        return compose(config_name="scratch135", overrides=[f"experiment={exp}", *overrides])


def _write_tokenizer(root):
    root.mkdir()
    characters = " abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = {"<eos>": 0, "<unk>": 1, **{ch: i for i, ch in enumerate(characters, 2)}}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="<eos>", eos_token="<eos>",
                             unk_token="<unk>").save_pretrained(root)
    (root / "config.json").write_text(json.dumps(scratch_assets.ARCHITECTURE))
    (root / "model.safetensors").write_bytes(b"not a model")


def _reduced_geometry(monkeypatch):
    # Keep the 30 layers and all architectural connections. Only shrink the matrix sizes.
    architecture = {**scratch_assets.ARCHITECTURE, "hidden_size": 24, "intermediate_size": 32,
                    "num_attention_heads": 3, "num_key_value_heads": 1, "head_dim": 8, "vocab_size": 128}
    monkeypatch.setattr(scratch_assets, "ARCHITECTURE", architecture)
    monkeypatch.setattr(scratch_assets, "parameter_report", lambda model, *_: {
        "unique": sum(p.numel() for p in model.parameters()),
    })


def _text_for(split, prefix):
    for i in range(10000):
        text = f"{prefix}{i}"
        if document_split(hashlib.sha256(text.encode()).hexdigest()) == split:
            return text
    raise AssertionError(split)


def _fixture_corpus(tmp_path, exp="e3"):
    cfg = scratch_config(exp, "training.device=cpu", "training.dtype=fp32", "training.world_size=1",
                         "training.seq_len=4", "training.global_batch_sequences=2", "training.micro_batch_sequences=1",
                         "training.target_input_tokens=40", "training.dev_interval=2", "training.dev_exact_windows=1",
                         "training.resume_interval=2", "training.checkpoint_fractions=[1.0]", "training.k3_per_block=1",
                         "model.attention_backend=dense", "model.checkpoint_layers=false", "inference.dtype=fp32",
                         "inference.length=4", "inference.limit=2", "inference.batch_size=1", "data.dev_input_tokens=8",
                         "data.test_input_tokens=8", "data.shard_ids=5", "data.tokenizer_batch_documents=2")
    cfg.assets.path = str(tmp_path / "assets")
    cfg.assets.revision = FIXTURE_REVISION
    source = tmp_path / "upstream"
    _write_tokenizer(source)
    scratch_assets.prepare_assets(cfg.assets, source)
    assert not (Path(cfg.assets.path) / "model.safetensors").exists()
    cfg.data.fineweb_revision = "offline-fixture"
    cfg.data.fineweb = str(tmp_path / "fineweb.jsonl")
    cfg.data.prepared_dir = str(tmp_path / "packed")
    documents = {split: [_text_for(split, f"{split} short "), _text_for(split, f"{split} long " * 24)]
                 for split in ("train", "dev", "test")}
    # One single-ID document ending before the first window, then a long document.
    digits = [str(i) for i in range(10)]
    short = next((digit for digit in digits if document_split(hashlib.sha256(digit.encode()).hexdigest()) == "train"))
    documents["train"][0] = short
    with Path(cfg.data.fineweb).open("w") as stream:
        for split, (short, long) in documents.items():
            if split == "train":
                rows = (short, "  " + short + "  ", long)
            else:
                rows = (long,)
                documents[split] = [long]
            for text in rows:
                stream.write(json.dumps({"text": text}) + "\n")
    return cfg, documents


@pytest.mark.parametrize("requested,expected", [
    (100_000_000, (381, 99_876_864, 48_768)), (3_000_000_000, (11_444, 2_999_975_936, 1_464_832)),
    (8_000_000_000, (30_517, 7_999_848_448, 3_906_176)),
    (10_620_345_600, (40_513, 10_620_239_872, 5_185_664)),
])
def test_budget_table(requested, expected):
    cfg = scratch_config("e0", f"training.target_input_tokens={requested}")
    budget = budget_for(cfg.training)
    assert (budget.steps, budget.effective, budget.required_sequences) == expected
    assert budget.batch_tokens == 262144 and budget.accumulation == 8
    assert requested - budget.effective == budget.discarded
    for world in (1, 2, 4):
        allocations = [rank_ids(3, 128, 4, world, rank) for rank in range(world)]
        assert [idx for group in zip(*allocations) for micro in group for idx in micro] == list(range(384, 512))
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "src/fbt_kv/conf")):
        legacy = compose(config_name="config")
    batch = legacy.training.global_batch_sequences * legacy.training.seq_len
    assert 100_000_000 // batch == 3051 and 3051 * batch == 99_975_168


def test_phases_and_invalid_configs():
    cfg = scratch_config("e3", "training.target_input_tokens=26214400")
    schedule = schedule_for(cfg.training, budget_for(cfg.training))
    assert [schedule.factor(i) for i in (0, 1, 2, 79, 99, 100)] == pytest.approx([0.5, 1, 1, 1, .1, .1])
    assert schedule.factor(80) < 1 and schedule.factor(80) > schedule.factor(98) > schedule.factor(99)
    cfg.training.target_input_tokens = 262144
    assert schedule_for(cfg.training, budget_for(cfg.training)).factor(0) == 1
    for target in (0, -1, 1, 2.5):
        cfg.training.target_input_tokens = target
        with pytest.raises(ValueError):
            validate(cfg)
    cfg.training.target_input_tokens = 3_000_000_000
    cfg.training.micro_batch_sequences = 5
    with pytest.raises(ValueError, match="divisible"):
        validate(cfg)
    cfg.training.micro_batch_sequences = 4
    cfg.model.global_layers_1based = [8, 16, 24, 32]
    with pytest.raises(ValueError, match="global layers"):
        validate(cfg)


def test_packing_order_boundaries_and_checksums(tmp_path):
    cfg, documents = _fixture_corpus(tmp_path)
    root = prepare_packed(cfg)
    manifest = verify_packed(cfg)
    assert manifest["skipped_duplicates"] == 1
    tokenizer = scratch_assets.tokenizer_at(cfg.assets.path)
    for split, texts in documents.items():
        corpus = PackedCorpus(root, split)
        manual = [i for text in texts for i in [*tokenizer.encode(text, add_special_tokens=False), 0]]
        x, y, mask, meta = corpus.batch(range(len(corpus)), "cpu")
        assert x.flatten().tolist() == manual[:y.numel()]
        assert y.flatten().tolist() == manual[1:y.numel() + 1]
        assert torch.equal(y[:-1, -1], x[1:, 0])
        assert mask.all() and len(corpus.arrays) > len(corpus) // 2
        assert manifest["sets"][split]["tail_positions"] == (len(manual) - 1) % corpus.length
        assert manifest["sets"][split]["documents"] == len(texts)
        assert len({row["sample_id"] for row in meta}) == len(corpus)
    assert prepare_packed(cfg) == root
    cfg.training.target_input_tokens = 100000
    with pytest.raises(ValueError, match=r"Insufficient train corpus: .* available.*100,000 required"):
        verify_packed(cfg)
    cfg.training.target_input_tokens = 40
    train_index = root / manifest["sets"]["train"]["document_hashes_file"]
    dev_index = root / manifest["sets"]["dev"]["document_hashes_file"]
    original = dev_index.read_bytes()
    forged = train_index.read_bytes()[:32] + original[32:]
    dev_index.write_bytes(forged)
    manifest_path = root / MANIFEST
    original_manifest = manifest_path.read_text()
    manifest["sets"]["dev"]["ordered_document_hashes_sha256"] = hashlib.sha256(forged).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="wrong hold-out split"):
        verify_packed(cfg)
    dev_index.write_bytes(original)
    manifest_path.write_text(original_manifest)
    path = root / manifest["sets"]["dev"]["shards"][0]["file"]
    path.write_bytes(b"\x02" + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="checksum"):
        verify_packed(cfg)


def test_scratch_real_parameter_counts_seed_fp32_and_hf(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Scratch must never load HF weights")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", forbidden)
    monkeypatch.setattr(LlamaForCausalLM, "from_pretrained", forbidden)
    cfg = scratch_config("e0", "model.attention_backend=dense", f"assets.revision={FIXTURE_REVISION}")
    source = tmp_path / "source"
    _write_tokenizer(source)
    cfg.assets.path = str(tmp_path / "assets")
    identity = scratch_assets.prepare_assets(cfg.assets, source)
    baseline = build_model(cfg).eval()
    assert all(p.dtype == torch.float32 for p in baseline.parameters())
    assert abs(float(baseline.llama.lm_head.weight.detach().std()) - 1 / 24) < .0001
    for length in (1, 7):
        ids = torch.arange(length)[None]
        with torch.inference_mode():
            hf = baseline.llama(ids, use_cache=False).logits
            actual = baseline.parallel_forward(ids).logits
        torch.testing.assert_close(actual, hf, atol=1e-4, rtol=1e-4)
    probes = {key: value.detach().flatten()[::10007].clone() for key, value in baseline.llama.named_parameters()}
    llama = baseline.llama
    del baseline
    from fbt_kv.model import HybridFBT

    for exp, expected in zip(("e0", "e1", "e2", "e3", "e4"), (134515008, 134515008, 136726874, 136726874, 134662465)):
        cfg = scratch_config(exp)
        validate(cfg)
        model = HybridFBT(llama, global_layers_1based=cfg.model.global_layers_1based,
                          feedback_mode=cfg.model.feedback_mode)
        model.assert_tied()
        counts = scratch_assets.parameter_report(model, cfg.experiment.id, 128)
        assert counts["unique"] == counts["trainable"] == expected
        assert counts["embedding"] == 28311552 and counts["backbone_without_embedding"] == 106203456
        del model
    del llama
    gc.collect()
    cfg = scratch_config("e3", "model.attention_backend=dense", "model.feedback_rank=16")
    model = build_model(cfg, scratch_identity=identity)
    assert model.parameter_report["feedback"] == 30 * 576 * 16 + 26
    for key, weight in model.llama.named_parameters():
        torch.testing.assert_close(weight.detach().flatten()[::10007], probes[key], atol=0, rtol=0)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_scratch_resume_and_inference(tmp_path, monkeypatch, capsys):
    _reduced_geometry(monkeypatch)
    cfg, _ = _fixture_corpus(tmp_path)
    prepare_packed(cfg)
    full, part = tmp_path / "full", tmp_path / "part"
    cfg.out = str(full)
    assert train(cfg)["status"] == "success"
    cfg.out = str(part)
    assert train(cfg, stop_after_steps=2)["status"] == "partial"
    assert not (part / "equal_tokens.pt").exists()
    assert (part / "time_cap.pt").exists()
    cfg.training.resume = str(part / "resume.pt")
    cfg.training.min_lr_ratio = .2
    with pytest.raises(ValueError, match="min_lr_ratio"):
        train(cfg)
    assert json.loads((part / "status.json").read_text())["status"] == "partial"
    cfg.training.min_lr_ratio = .1
    data_manifest = Path(cfg.data.prepared_dir) / MANIFEST
    original = data_manifest.read_text()
    data_manifest.write_text(original + "\n")
    with pytest.raises(ValueError, match="manifest_sha256"):
        train(cfg)
    data_manifest.write_text(original)
    assert train(cfg)["status"] == "success"
    refs, actual = [_rows(path / "metrics.jsonl") for path in (full, part)]
    assert [row["next_sample_index"] for row in actual] == [2, 4, 6, 8, 10]
    for expected, row in zip(refs, actual):
        for key in ("lr_backbone", "lr_feedback", "K", "loss", "forward_token_evaluations", "dev", "gates"):
            assert row[key] == expected[key]
    assert actual[-1]["unique_input_positions"] == 40
    assert actual[-1]["dev"]["parallel_K4"]["target_tokens"] == 8
    assert actual[-1]["dev"]["exact"]["windows"] == 1
    assert actual[-1]["lr_backbone"] == pytest.approx(.0001)
    left, right = [torch.load(path / "resume.pt", weights_only=False) for path in (full, part)]
    assert left["next_sample_index"] == right["next_sample_index"] == 10
    assert left["rng"][0]["python"] == right["rng"][0]["python"]
    assert torch.equal(left["rng"][0]["torch"], right["rng"][0]["torch"])
    for key, weight in left["weights"].items():
        torch.testing.assert_close(weight, right["weights"][key], atol=0, rtol=0)
    cfg.inference.checkpoint = str(part / "equal_tokens.pt")
    cfg.inference.mode = "parallel"
    cfg.model.local_model_path = str(tmp_path / "missing-360m")
    cfg.out = str(tmp_path / "eval")
    evaluate(cfg)
    assert _rows(Path(cfg.out) / "eval_results.jsonl")[0]["n_targets"] == 8
    model, meta, _ = load_inference_model(cfg)
    assert meta["profile"] == "scratch135"
    model.assert_tied()
    assert greedy_ids(model, torch.tensor([[2, 3]]), 2).shape == (1, 2)
    from fbt_kv.cli import main

    cfg.action = "generate"
    cfg.inference.prompt = "a"
    cfg.inference.generation_tokens = 1
    main.__wrapped__(cfg)
    assert capsys.readouterr().out.endswith("\n")
    path = Path(cfg.assets.path) / "tokenizer.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_inference_model(cfg)


def _gloo_rank(rank, cfg, port):
    with pytest.MonkeyPatch.context() as monkeypatch:
        _reduced_geometry(monkeypatch)
        for key, value in {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "WORLD_SIZE": 2,
                           "RANK": rank, "LOCAL_RANK": rank}.items():
            monkeypatch.setenv(key, str(value))
        torch.set_num_threads(1)
        train(cfg, stop_after_steps=1)
        cfg.training.resume = str(Path(cfg.out) / "resume.pt")
        train(cfg)


def test_gloo_rank_union_matches_one_rank(tmp_path, monkeypatch):
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch built without Gloo")
    _reduced_geometry(monkeypatch)
    cfg, _ = _fixture_corpus(tmp_path, "e0")
    cfg.data.dev_input_tokens = 12
    cfg.training.target_input_tokens = 16
    prepare_packed(cfg)
    cfg.out = str(tmp_path / "single")
    cfg.training.micro_batch_sequences = 2
    train(cfg)
    cfg.out = str(tmp_path / "accum")
    cfg.training.micro_batch_sequences = 1
    train(cfg)
    cfg.out = str(tmp_path / "ddp")
    cfg.training.world_size = 2
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_gloo_rank, args=(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), port),
                                nprocs=2, join=True)
    left, right = [_rows(tmp_path / tag / "metrics.jsonl") for tag in ("single", "ddp")]
    for a, b in zip(left, right):
        assert a["loss"] == pytest.approx(b["loss"], abs=1e-6)
        assert b["next_sample_index"] == a["next_sample_index"]
        assert a["supervised_target_tokens_seen"] == b["supervised_target_tokens_seen"]
    assert left[-1]["dev"]["parallel_K1"]["target_tokens"] == right[-1]["dev"]["parallel_K1"]["target_tokens"] == 12
    for a, b, c in zip(*(torch.load(tmp_path / tag / "equal_tokens.pt", weights_only=True)["weights"].values()
                        for tag in ("single", "accum", "ddp"))):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=2e-6)
        torch.testing.assert_close(a, c, atol=1e-6, rtol=2e-6)


def test_launcher_dry_run(tmp_path):
    cfg, _ = _fixture_corpus(tmp_path)
    prepare_packed(cfg)
    args = ["bash", str(ROOT / "scripts/pretrain_135m.sh"), "--dry-run", "--experiment", "e3",
            "--gpus", "1", "--out", str(tmp_path / "unused"), "--", f"assets.path={cfg.assets.path}",
            f"assets.revision={FIXTURE_REVISION}", f"data.prepared_dir={cfg.data.prepared_dir}",
            "data.dev_input_tokens=8", "training.seq_len=4",
            "training.target_input_tokens=40", "training.global_batch_sequences=2", "training.micro_batch_sequences=1"]
    result = subprocess.run(args, env={**os.environ, "FBT_PYTHON": sys.executable},
                            capture_output=True, check=True, text=True)
    assert '"effective": 40' in result.stdout and "--ntasks=1" in result.stdout and "--gres=gpu:1" in result.stdout
    assert not (tmp_path / "unused").exists()


def test_profile_counts_only_measured_steps(tmp_path, monkeypatch):
    _reduced_geometry(monkeypatch)
    cfg, _ = _fixture_corpus(tmp_path)
    prepare_packed(cfg)
    cfg.training.measure_steps = 2
    cfg.training.profile_warmup_steps = 1
    cfg.out = str(tmp_path / "profile")
    status = train(cfg)
    assert status["status"] == "profile_complete" and status["optimizer_step"] == 3
    assert not (Path(cfg.out) / "resume.pt").exists()
    summary = json.loads((Path(cfg.out) / "profile.json").read_text())
    assert summary["measured_steps"] == 2 and sum(summary["samples_by_k"].values()) == 2
    assert summary["budget"]["steps"] == 5
    assert summary["measured_node_input_tokens_per_second"] == pytest.approx(16 / summary["timed_update_seconds"])
    assert summary["flops"] is None


def test_pg19_optional_without_train_or_synthetic(tmp_path, monkeypatch):
    _reduced_geometry(monkeypatch)
    cfg, _ = _fixture_corpus(tmp_path)
    cfg.data.pg19 = str(tmp_path / "pg19")
    cfg.data.pg19_revision = "offline-fixture"
    cfg.data.diagnostic_dir = str(tmp_path / "diagnostics")
    cfg.data.natural_per_length = 1
    cfg.data.synthetic_per_bin = 0
    for split in ("validation", "test"):
        directory = Path(cfg.data.pg19) / split
        directory.mkdir(parents=True)
        (directory / "book.txt").write_text(f"small fixture book {split}")
    from fbt_kv.diagnostics import open_diagnostic, prepare_diagnostics

    prepare_diagnostics(cfg)
    cfg.inference.suite = "pg19"
    assets = scratch_assets.verify_assets(cfg.assets)
    corpus = open_diagnostic(cfg, assets)
    ids, labels, mask, meta = corpus.batch([0], "cpu")
    assert torch.equal(ids[:, 1:], labels[:, :-1]) and mask.all()
    assert meta[0]["source"] == "pg19"


def test_arrow_records_support_stream_and_file(tmp_path):
    pa = pytest.importorskip("pyarrow")
    from fbt_kv.data import _records

    batch = pa.record_batch({"id": [1, 2], "text": ["first", "second"]})
    for writer in (pa.ipc.new_stream, pa.ipc.new_file):
        path = tmp_path / (writer.__name__ + ".arrow")
        with writer(str(path), batch.schema) as stream:
            stream.write_batch(batch)
        assert list(_records(path)) == [(1, "first"), (2, "second")]


def test_fresh_variants_from_completed_e0(tmp_path, monkeypatch):
    _reduced_geometry(monkeypatch)
    cfg, _ = _fixture_corpus(tmp_path, "e0")
    cfg.training.target_input_tokens = 16
    parent_data = prepare_packed(cfg)
    base = tmp_path / "base"
    cfg.out = str(base)
    train(cfg)
    checkpoint = base / "equal_tokens.pt"
    source = torch.load(checkpoint, weights_only=True)
    assets = scratch_assets.verify_assets(cfg.assets)
    parent_hash = source["meta"]["train_manifest_sha256"]
    with pytest.raises(ValueError, match="different E0"):
        load_e0_checkpoint(checkpoint, assets, "wrong")
    status = (base / "status.json").read_text()
    (base / "status.json").write_text(json.dumps({"status": "partial"}))
    with pytest.raises(ValueError, match="partial"):
        load_e0_checkpoint(checkpoint, assets)
    (base / "status.json").write_text(status)
    cfg.data.exclude_train_dir = str(parent_data)
    cfg.data.prepared_dir = str(tmp_path / "fresh")
    with pytest.raises(ValueError, match="Insufficient train corpus"):
        prepare_packed(cfg)
    text = _text_for("train", "unseen document " * 6)
    with Path(cfg.data.fineweb).open("a") as stream:
        stream.write(json.dumps({"text": text}) + "\n")
    fresh = prepare_packed(cfg)
    manifest = verify_packed(cfg)
    assert manifest["excluded_train_manifest_sha256"] == parent_hash
    assert (fresh / "train-documents.sha256").read_bytes() == hashlib.sha256(text.encode()).digest()
    for split in ("dev", "test"):
        assert (fresh / f"{split}-000000.u16").read_bytes() == (parent_data / f"{split}-000000.u16").read_bytes()
    cfg.training.init_checkpoint = str(checkpoint)
    backbone, origin = load_e0_checkpoint(checkpoint, assets, parent_hash)
    for i in range(5):
        cfg.experiment = scratch_config(f"e{i}").experiment
        model = build_model(cfg, initial_backbone=backbone)
        model.assert_tied()
        for key, tensor in model.llama.state_dict().items():
            assert torch.equal(tensor, source["weights"]["llama." + key])
        assert bool(list(model.feedback.parameters())) == (i >= 2)
    cfg.out = str(tmp_path / "variant")
    train(cfg, stop_after_steps=1)
    cfg.training.resume = str(Path(cfg.out) / "resume.pt")
    train(cfg)
    result = torch.load(Path(cfg.out) / "equal_tokens.pt", weights_only=True)
    assert result["meta"]["identity"]["initialization"]["parent"] == origin
    assert result["meta"]["run_id"] != source["meta"]["run_id"]
    assert result["meta"]["input_tokens_seen"] == 16
    assert [row["sample_index_start"] for row in _rows(Path(cfg.out) / "metrics.jsonl")] == [0, 2]
