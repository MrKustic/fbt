"""Pinned offline assets and strict loading of the original Llama weights."""

import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from .model import HybridFBT
from .config import is_scratch, is_temporal, validate_experiment

MODEL_ID = "HuggingFaceTB/SmolLM2-360M"
EXPECTED = {
    "model_type": "llama", "num_hidden_layers": 32, "hidden_size": 960,
    "intermediate_size": 2560, "num_attention_heads": 15, "num_key_value_heads": 5,
    "head_dim": 64, "vocab_size": 49152, "max_position_embeddings": 8192,
    "rope_theta": 100000, "rope_scaling": None, "rope_interleaved": False,
    "rms_norm_eps": 1e-5, "hidden_act": "silu", "attention_bias": False,
    "attention_dropout": 0.0, "tie_word_embeddings": True, "bos_token_id": 0, "eos_token_id": 0,
}
PARAMETERS = {"E0": 361821120, "E1": 361821120, "E2": 365753308,
              "E3": 365753308, "E4": 362066881}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def prepare_model(path, revision, source=None):
    if source:
        import shutil
        source = Path(source)
        if not revision or len(revision) != 40:
            raise ValueError("Provide the original 40-character HF commit for a local snapshot")
        path.mkdir(parents=True, exist_ok=True)
        for file in sorted(source.iterdir()):
            if file.is_file() and (file.suffix in {".json", ".safetensors"} or file.name == "tokenizer.model"):
                shutil.copyfile(file, path / file.name)
    else:
        revision = HfApi().model_info(MODEL_ID, revision=revision or "main").sha
        snapshot_download(MODEL_ID, revision=revision, local_dir=path,
                          allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    files = {f.name: digest(f) for f in sorted(path.iterdir()) if f.is_file() and f.name != "asset_manifest.json"}
    if "config.json" not in files or "tokenizer.json" not in files or not any(
        suffix.endswith(".safetensors") for suffix in files
    ):
        raise ValueError("Model snapshot is missing tokenizer, config or weights")
    manifest = {"hf_id": MODEL_ID, "revision": revision, "sha256": files}
    (path / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def asset_manifest(path):
    manifest = json.loads((Path(path) / "asset_manifest.json").read_text())
    if manifest["hf_id"] != MODEL_ID or len(manifest["revision"]) != 40:
        raise ValueError("Use a pinned SmolLM2 base snapshot prepared with prepare_model")
    return manifest


def make_llama(cfg):
    if cfg.tiny:
        values = OmegaConf.to_container(cfg.tiny_llama, resolve=True)
        return LlamaForCausalLM(LlamaConfig(**values, tie_word_embeddings=True,
                                           attn_implementation="eager"))
    path = Path(cfg.local_model_path)
    manifest = asset_manifest(path)
    if cfg.revision is not None and cfg.revision != manifest["revision"]:
        raise ValueError("Configured pretrained revision differs from local snapshot")
    model, info = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
    )
    ignored_tied = {"lm_head.weight"} if model.lm_head.weight is model.model.embed_tokens.weight else set()
    if set(info["missing_keys"]) - ignored_tied or any(
        info.get(key) for key in ("unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Unexpected pretrained key mapping: {info}")
    for key, expected in EXPECTED.items():
        actual = getattr(model.config, key, False if key == "rope_interleaved" else None)
        if actual != expected:
            raise ValueError(f"SmolLM2 config {key}={actual!r}; expected {expected!r}")
    if sum(p.numel() for p in model.parameters()) != PARAMETERS["E0"]:
        raise ValueError("Unexpected unique SmolLM2 parameter count")
    return model


def load_e0_checkpoint(path, assets, parent_manifest_hash=None):
    """Validate a completed scratch E0 run before transferring its backbone."""
    path = Path(path)
    if path.name != "equal_tokens.pt" or not path.is_file():
        raise ValueError(f"Expected completed E0 equal_tokens.pt at {path}")
    status = json.loads((path.parent / "status.json").read_text())
    if status["status"] != "success":
        raise ValueError(f"Base E0 has status {status['status']}; complete it before starting variants")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = payload["meta"]
    source = OmegaConf.create(payload["config"])

    validate_experiment(source)
    if (not is_scratch(source) or source.experiment.id != "E0" or source.model.tiny
            or meta.get("profile") != "scratch135" or meta.get("experiment") != "E0"
            or meta.get("training_status") != "success" or meta["identity"]["assets"] != assets):
        raise ValueError("Expected a complete scratch135 E0 with identical architecture and tokenizer")
    if (status["run_id"] != meta["run_id"] or status["optimizer_step"] != meta["step"]
            or meta["step"] != meta["budget"]["steps"]
            or status["input_tokens_seen"] != meta["input_tokens_seen"]
            or meta["input_tokens_seen"] != meta["budget"]["effective"]
            or meta["target_input_tokens"] != meta["input_tokens_seen"]):
        raise ValueError("E0 status, step or token budget disagrees with snapshot")
    if parent_manifest_hash and meta["train_manifest_sha256"] != parent_manifest_hash:
        raise ValueError("The continuation dataset excluded a different E0 training corpus")
    weights = payload["weights"]
    if not weights or any(not name.startswith("llama.") for name in weights):
        raise ValueError("E0 snapshot must contain only Llama backbone weights")
    backbone = {name.removeprefix("llama."): tensor for name, tensor in weights.items()}
    if not torch.equal(backbone["lm_head.weight"], backbone["model.embed_tokens.weight"]):
        raise ValueError("Base E0 head and embedding disagree")
    origin = {key: meta[key] for key in ("checkpoint_id", "step", "input_tokens_seen", "train_manifest_sha256")}
    return backbone, {**origin, "sha256": digest(path)}


def _temporal_model(config, weights, identity, gain):
    from .scratch_assets import make_scratch_llama
    from .temporal import TemporalModel
    from .temporal_assets import fingerprint, load_base, verify_temporal

    validate_experiment(config)
    identity = identity or verify_temporal(config.assets)
    variant = config.experiment.id
    if weights is None:
        llama = load_base(config.assets.path)
    else:
        llama = make_scratch_llama(identity["architecture"])
        if variant != "T0" and gain is None:
            raise ValueError("Temporal snapshot missing initial embedding RMS")
    options = dict(attention_backend=config.model.attention_backend,
                   checkpoint_layers=config.model.checkpoint_layers, loss_chunk_size=config.model.loss_chunk_size)
    if variant == "T0":
        model = HybridFBT(llama, global_layers_1based="all", **options)
    else:
        model = TemporalModel(llama, variant, config.training.grad_passes, gain=gain, **options)
    if weights is not None:
        if not torch.equal(weights["llama.model.embed_tokens.weight"], weights["llama.lm_head.weight"]):
            raise ValueError("Temporal snapshot has inconsistent tied weights")
        model.load_state_dict(weights, strict=True)
    model.assert_tied()
    model.parameter_report = temporal_counts(model, variant)
    if weights is None:
        model.initial_fingerprint = fingerprint(llama)
    return model


def temporal_counts(model, variant):
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.llama.parameters())
    extra = {"T0": 0, "T1": 756, "T2": 332532, "T4": 2484, "T6": 334260}
    if (backbone, total - backbone) != (134515008, extra[variant]) or not all(p.requires_grad for p in model.parameters()):
        raise ValueError(f"Incorrect temporal parameter count {variant}: {total}")
    return {"unique": total, "trainable": total, "backbone": backbone, "temporal": total - backbone}


def build_model(config, weights=None, *, scratch_identity=None, initial_backbone=None, initial_gain=None):
    if is_temporal(config):
        return _temporal_model(config, weights, scratch_identity, initial_gain)
    settings = config.model
    scratch = is_scratch(config)
    if scratch:
        from .scratch_assets import make_scratch_llama, parameter_report, verify_assets

        identity = scratch_identity if scratch_identity is not None else verify_assets(config.assets)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.training.seed)
        llama = make_scratch_llama(identity["architecture"]) if scratch else make_llama(settings)
    if initial_backbone is not None:
        if not scratch or weights is not None:
            raise ValueError("A base E0 backbone is only valid for a fresh scratch135 variant")
        llama.load_state_dict(initial_backbone, strict=True)
    model = HybridFBT(
        llama, seed=config.training.seed, global_layers_1based=settings.global_layers_1based,
        local_window=settings.local_window, feedback_mode=settings.feedback_mode,
        feedback_rank=settings.feedback_rank, gate_init=settings.gate_init,
        projection_init_std=settings.projection_init_std, attention_backend=settings.attention_backend,
        far_backend=settings.far_backend, checkpoint_layers=settings.checkpoint_layers,
        loss_chunk_size=settings.loss_chunk_size,
    )
    if weights is not None:
        if scratch:
            tied = [weights.get(name) for name in ("llama.model.embed_tokens.weight", "llama.lm_head.weight")]
            if all(tensor is not None for tensor in tied) and tied[0].data_ptr() != tied[1].data_ptr():
                if not torch.equal(*tied):
                    raise ValueError("Scratch checkpoint stores different weights for tied embedding/LM head")
        model.load_state_dict(weights, strict=True)
        model.assert_tied()
    if scratch:
        model.parameter_report = parameter_report(model, config.experiment.id, settings.feedback_rank)
    elif not settings.tiny and sum(p.numel() for p in model.parameters()) != PARAMETERS[config.experiment.id]:
        raise ValueError("Experiment does not match the specified parameter count")
    return model
