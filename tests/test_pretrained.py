import os
from pathlib import Path

import pytest
import torch

from fbt_kv.model import HybridFBT
from fbt_kv.pretrained import PARAMETERS, make_llama
from fbt_kv.synthetic import TASKS, build_example

from conftest import tiny_config


def test_tiny_e0_matches_hf(model_factory):
    model = model_factory("e0")
    for length in (1, 9, 21):
        ids = torch.arange(length)[None]
        with torch.no_grad():
            hf_logits = model.llama(ids, use_cache=False).logits
        torch.testing.assert_close(model.parallel_forward(ids).logits, hf_logits, atol=2e-7, rtol=2e-6)


@pytest.fixture(scope="module")
def pretrained_path():
    value = os.getenv("FBT_MODEL_PATH")
    if not value or not (Path(value) / "asset_manifest.json").is_file():
        pytest.skip("Set FBT_MODEL_PATH to a prepared offline SmolLM2 snapshot")
    return value


@pytest.mark.pretrained
def test_actual_parameter_counts_and_hf_fp32(pretrained_path):
    cfg = tiny_config(model={"tiny": False, "local_model_path": pretrained_path})
    llama = make_llama(cfg.model).eval()
    for exp, mode in zip(PARAMETERS, ("none", "none", "full", "far", "last_hidden")):
        layers = "all" if exp == "E0" else [8, 16, 24, 32]
        model = HybridFBT(llama, global_layers_1based=layers, feedback_mode=mode).eval()
        assert sum(p.numel() for p in model.parameters()) == PARAMETERS[exp]
        assert all(p.requires_grad for p in model.parameters())
        model.assert_tied()
        if exp == "E0":
            for length in (1, 9, 33):
                ids = torch.randint(0, model.config.vocab_size, (1, length))
                with torch.no_grad():
                    reference = llama(ids, use_cache=False).logits
                actual = model.parallel_forward(ids).logits
                print(f"HF FP32 length {length}, max abs: {(actual - reference).abs().max().item():.7g}")
                torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)


@pytest.mark.pretrained
def test_real_tokenizer_synthetic_boundaries(pretrained_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(pretrained_path, local_files_only=True)
    for task in TASKS:
        for distance in (128, 512, 1024, 1536):
            row, meta = build_example(tokenizer, 2048, distance, task, "test", 42)
            assert len(row) == 2049
            assert meta["distance"] == distance
            assert row[meta["answer_start"]:].tolist() == meta["answer_ids"]
            expected = tokenizer.decode(meta["answer_ids"]).strip()
            assert expected == meta["answer"] + "."


@pytest.mark.pretrained
def test_prepare_real_tokenizer_corpus_from_local_sources(pretrained_path, tmp_path):
    import hashlib
    import json
    from collections import Counter

    from fbt_kv.data import Corpus, prepare_data
    from fbt_kv.data_verify import verify_data

    fineweb = tmp_path / "fineweb.jsonl"
    counts = Counter()
    with fineweb.open("w") as stream:
        for i in range(500):
            text = "".join(f"Document number {i}, test passage {j}. This sample chapter contains only fixture tokens. "
                           for j in range(120))
            bucket = int(hashlib.sha256(text.strip().encode()).hexdigest()[:8], 16) % 100
            split = "dev" if bucket < 5 else "test" if bucket < 10 else "train"
            if counts[split] < 6:
                counts[split] += 1
                stream.write(json.dumps({"id": f"fineweb-{i}", "text": text}) + "\n")
            if all(counts[split] == 6 for split in ("train", "dev", "test")):
                break
    assert min(counts.values()) == 6
    pg19 = tmp_path / "pg19"
    for split in ("train", "validation", "test"):
        directory = pg19 / split
        directory.mkdir(parents=True)
        for i in range(4 if split == "train" else 2):
            text = "".join(f"A fixture book numbered {i} from {split}, page {j}. Water flowed by the bridge. "
                           for j in range(100))
            (directory / f"{split}-{i}.txt").write_text(text)
    cfg = tiny_config(model={"tiny": False, "local_model_path": pretrained_path},
                      training={"seq_len": 320, "target_max_input_tokens": 6400},
                      inference={"lengths": [320, 512]},
                      data={"tiny": False, "fineweb": str(fineweb), "fineweb_revision": "local-fixture",
                            "pg19": str(pg19), "pg19_revision": "local-fixture", "distances": [96, 128]})
    root = prepare_data(cfg, output=tmp_path / "prepared")
    train = Corpus(root)
    assert Counter(row["source"] for row in train.metadata) == {"fineweb_edu": 16, "pg19": 2, "synthetic": 2}
    train_docs = {row["doc_sha256"] for row in train.metadata if row["source"] != "synthetic"}
    for split in ("dev", "test"):
        books_by_length = []
        for length in (320, 512):
            corpus = Corpus(root, split, "natural", length)
            assert len(corpus) == 4 and len(corpus.ids[0]) == length + 1
            assert train_docs.isdisjoint(row["doc_sha256"] for row in corpus.metadata)
            books_by_length.append({row["doc_id"] for row in corpus.metadata if row["source"] == "pg19"})
        assert len(books_by_length[0]) == 2 and books_by_length[0] == books_by_length[1]
        synthetic = Corpus(root, split, "synthetic", 320)
        ids, labels, mask, meta = synthetic.batch([0], "cpu")
        assert labels[mask].tolist() == meta[0]["answer_ids"]
        assert ids.shape == (1, 320)

    cfg.data.prepared_dir = str(root)
    cfg.out = str(tmp_path / "verified")
    report = verify_data(cfg)
    assert report["status"] == "verified"
    assert report["pilot"]["max_whole_batch_input_tokens"] == 6400
    assert len(report["sets"]) == 7
    shard = root / "train.jsonl"
    shard.write_text(shard.read_text() + "\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_data(cfg)
