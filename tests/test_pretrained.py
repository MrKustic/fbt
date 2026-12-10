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
