"""Pinned SmolLM2-135M architecture and tokenizer, without upstream weights."""

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
PINNED_REVISION = "4e53f736cbb20a9a0f56b4c4bf378d9f306ff915"
PINNED_SHA256 = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}
FILES = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.json", "merges.txt"}
REQUIRED = {"config.json", "tokenizer.json", "tokenizer_config.json"}
ARCHITECTURE = {
    "model_type": "llama", "hidden_size": 576, "intermediate_size": 1536,
    "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
    "head_dim": 64, "vocab_size": 49152, "tie_word_embeddings": True,
    "bos_token_id": 0, "eos_token_id": 0, "max_position_embeddings": 8192,
    "rope_theta": 100000, "rope_scaling": None, "rope_interleaved": False,
    "hidden_act": "silu", "rms_norm_eps": 1e-5, "initializer_range": 1 / 24,
    "attention_bias": False, "mlp_bias": False, "attention_dropout": 0.0,
}
INITIALIZER = "HF Llama normal(0, initializer_range), zero biases, unit RMSNorm, tied lm_head"


def _reference(cfg):
    if cfg.hf_id != MODEL_ID or not isinstance(cfg.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", cfg.revision):
        raise ValueError(f"Set assets.hf_id={MODEL_ID} and pin its full 40-character commit")
    return {"hf_id": MODEL_ID, "revision": cfg.revision}


def _validate_architecture(raw):
    defaults = {"head_dim": raw.get("hidden_size", 0) // max(1, raw.get("num_attention_heads", 1)),
                "mlp_bias": False, "rope_interleaved": False}
    for key, expected in ARCHITECTURE.items():
        actual = raw.get(key, defaults.get(key))
        if actual != expected:
            raise ValueError(f"Scratch architecture {key}={actual!r}; expected {expected!r}")


def tokenizer_at(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)


def _validate_tokenizer(path):
    raw = json.loads((path / "tokenizer.json").read_text())
    tok = tokenizer_at(path)
    vocab = tok.get_vocab()
    if (raw.get("model", {}).get("type") != "BPE" or not tok.is_fast
            or (tok.bos_token_id, tok.eos_token_id) != (0, 0) or not vocab
            or min(vocab.values()) != 0 or max(vocab.values()) >= ARCHITECTURE["vocab_size"]):
        raise ValueError("Invalid scratch tokenizer: expected BPE with BOS/EOS=0 and IDs inside the model vocabulary")


def _identity(root, reference):
    from .pretrained import digest

    files = {path.name: digest(path) for path in sorted(root.iterdir()) if path.is_file()}
    files.pop("asset_manifest.json", None)
    if not REQUIRED <= files.keys() <= FILES:
        raise ValueError(f"Missing or non-allowlisted asset files at {root}: {sorted(files)}")
    if reference["revision"] == PINNED_REVISION:
        mismatches = [name for name, checksum in files.items() if PINNED_SHA256[name] != checksum]
        if mismatches:
            raise ValueError(f"Pinned scratch asset SHA-256 mismatch at {root}: {mismatches}")
    _validate_architecture(json.loads((root / "config.json").read_text()))
    tokenizer_hashes = {name: checksum for name, checksum in files.items() if name != "config.json"}
    fingerprint = hashlib.sha256(json.dumps(tokenizer_hashes, sort_keys=True).encode()).hexdigest()
    return {"format": "fbt-scratch-assets-v1", **reference, "sha256": files,
            "tokenizer_sha256": fingerprint, "architecture": ARCHITECTURE,
            "bos_token_id": 0, "eos_token_id": 0}


def verify_assets(cfg):
    reference = _reference(cfg)
    root = Path(cfg.path)
    manifest_path = root / "asset_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Prepare scratch tokenizer and config first: {manifest_path}")
    saved = json.loads(manifest_path.read_text())
    current = _identity(root, reference)
    if saved != current:
        raise ValueError(f"Scratch asset identity or SHA-256 mismatch at {root}")
    _validate_tokenizer(root)
    return current


def prepare_assets(cfg, source=None):
    reference = _reference(cfg)
    root = Path(cfg.path)
    if root.exists():
        return verify_assets(cfg)
    if source:
        source = Path(source)
        origin_path = source / "asset_manifest.json"
        if not origin_path.is_file():
            origin_path = source / ".download-manifest.json"
        if origin_path.is_file():
            origin = json.loads(origin_path.read_text())
            claimed_id = origin.get("hf_id", origin.get("repo_id", origin.get("repository")))
            claimed_revision = origin.get("revision", origin.get("sha"))
            if ((claimed_id and claimed_id != reference["hf_id"])
                    or (claimed_revision and claimed_revision != reference["revision"])):
                raise ValueError(f"Local source provenance differs from pinned HF identity: {origin_path}")
    else:
        source = Path(snapshot_download(MODEL_ID, revision=cfg.revision, allow_patterns=sorted(FILES)))
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scratch-assets-", dir=root.parent) as temp:
        stage = Path(temp) / "assets"
        stage.mkdir()
        for name in sorted(FILES):
            if (source / name).is_file():
                shutil.copyfile(source / name, stage / name)
        manifest = _identity(stage, reference)
        _validate_tokenizer(stage)
        (stage / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(root)
    return manifest


def make_scratch_llama(architecture):
    _validate_architecture(architecture)
    cfg = LlamaConfig(**architecture, attn_implementation="eager", torch_dtype=torch.float32)
    llama = LlamaForCausalLM(cfg).float()
    if llama.lm_head.weight is not llama.model.embed_tokens.weight:
        raise ValueError("Scratch Llama initialization failed to tie the LM head")
    return llama


def initialization(asset, seed):
    return {"seed": seed, "dtype": "fp32", "scheme": INITIALIZER,
            "initializer_range": asset["architecture"]["initializer_range"]}


def parameter_report(model, exp, rank):
    embedding = model.llama.model.embed_tokens.weight.numel()
    backbone = sum(p.numel() for p in model.llama.parameters())
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected_feedback = {"E0": 0, "E1": 0, "E2": 30 * 576 * rank + 26,
                         "E3": 30 * 576 * rank + 26, "E4": 2 * 576 * rank + 1}[exp]
    if (embedding, backbone, total, trainable) != (28311552, 134515008, 134515008 + expected_feedback, total):
        raise ValueError(f"Unexpected scratch parameter counts for {exp}: {embedding}, {backbone}, {total}, {trainable}")
    return {"unique": total, "trainable": trainable, "embedding": embedding,
            "backbone_without_embedding": backbone - embedding, "feedback": total - backbone}
