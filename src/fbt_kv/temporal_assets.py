"""Offline Base weights for Temporal Residual. Only prepare_temporal may access HF."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import LlamaForCausalLM

from . import scratch_assets as base
from .pretrained import digest

WEIGHTS = "model.safetensors"
WEIGHTS_HASH = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


def _identity(cfg, root):
    if (cfg.hf_id, cfg.revision) != (base.MODEL_ID, base.PINNED_REVISION):
        raise ValueError("Temporal requires the pinned SmolLM2-135M Base release")
    hashes = {**base.PINNED_SHA256, WEIGHTS: WEIGHTS_HASH}
    files = {f.name for f in root.iterdir() if f.name != "asset_manifest.json"}
    if files != hashes.keys():
        raise ValueError(f"Missing or unexpected temporal assets: {files ^ hashes.keys()}")
    for name, expected in hashes.items():
        if digest(root / name) != expected:
            raise ValueError(f"Temporal SHA-256 mismatch for {name}, expected {expected}")
    base._validate_architecture(json.loads((root / "config.json").read_text()))
    base._validate_tokenizer(root)
    tok = {name: hashes[name] for name in base.FILES if name != "config.json"}
    return {"format": "fbt-temporal-v1", "hf_id": cfg.hf_id, "revision": cfg.revision,
            "architecture": base.ARCHITECTURE, "sha256": hashes, "eos_token_id": 0, "bos_token_id": 0,
            "tokenizer_sha256": hashlib.sha256(json.dumps(tok, sort_keys=True).encode()).hexdigest()}


def verify_temporal(cfg):
    root = Path(cfg.path)
    saved = root / "asset_manifest.json"
    if not saved.is_file():
        raise ValueError(f"Run temporal135 action=prepare_model first: {root}")
    identity = _identity(cfg, root)
    if json.loads(saved.read_text()) != identity:
        raise ValueError("Temporal asset manifest differs from the pinned release")
    return identity


def prepare_temporal(cfg, source=None):
    if (cfg.hf_id, cfg.revision) != (base.MODEL_ID, base.PINNED_REVISION):
        raise ValueError("Expected the pinned SmolLM2-135M Base release")
    root = Path(cfg.path)
    if root.exists():
        return verify_temporal(cfg)
    cached = Path(cfg.tokenizer_source)
    reuse = {name for name in base.FILES if (cached / name).is_file()
             and digest(cached / name) == base.PINNED_SHA256[name]}
    needed = sorted((base.FILES - reuse) | {WEIGHTS})
    origin = Path(source or snapshot_download(cfg.hf_id, revision=cfg.revision, allow_patterns=needed))
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "assets"
        stage.mkdir()
        for name in sorted(base.FILES | {WEIGHTS}):
            shutil.copyfile((cached if name in reuse else origin) / name, stage / name)
        identity = _identity(cfg, stage)
        (stage / "asset_manifest.json").write_text(json.dumps(identity, indent=2) + "\n")
        stage.rename(root)
    return identity


def load_base(path):
    model, info = LlamaForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
    )
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        raise ValueError("Temporal Base requires a tied LM head")
    state = model.state_dict()
    with safe_open(Path(path) / WEIGHTS, framework="pt", device="cpu") as source:
        keys = set(source.keys())
        if keys - state.keys() or (state.keys() - keys) - {"lm_head.weight"}:
            raise ValueError("Unexpected or missing Base tensor names")
        for key in keys:
            if not torch.equal(source.get_tensor(key).float(), state[key]):
                raise ValueError(f"Base tensor mismatch: {key}")
    if set(info["missing_keys"]) - {"lm_head.weight"} or any(
        info.get(key) for key in ("unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Invalid Base checkpoint: {info}")
    return model


def fingerprint(llama):
    result = hashlib.sha256()
    for name, param in llama.named_parameters():
        result.update(name.encode())
        result.update(memoryview(param.detach().cpu().contiguous().numpy()).cast("B"))
    return result.hexdigest()
