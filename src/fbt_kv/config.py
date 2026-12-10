"""Validation shared by the Hydra entry points."""

from pathlib import Path

from omegaconf import OmegaConf


def save_config(config, path):
    Path(path).write_text(OmegaConf.to_yaml(config, resolve=True))


def training_protocol(config):
    """The training choices shared across the five matched pilot runs."""
    training = OmegaConf.to_container(config.training, resolve=True)
    model = OmegaConf.to_container(config.model, resolve=True)
    training_keys = (
        "seed", "dtype", "seq_len", "global_batch_sequences", "grad_passes", "fixed_k",
        "k3_per_block", "lr_backbone", "lr_feedback", "adam_betas", "adam_eps",
        "weight_decay", "warmup_fraction", "clip_grad_norm", "target_max_input_tokens",
    )
    model_keys = (
        "tiny", "local_window", "feedback_rank", "gate_init", "projection_init_std",
        "attention_backend", "far_backend", "checkpoint_layers", "loss_chunk_size",
    )
    return {"training": {key: training[key] for key in training_keys},
            "model": {key: model[key] for key in model_keys}}


def validate_experiment(config):
    if config.model.tiny:
        return
    exp = config.experiment.id
    expected = {"E0": "none", "E1": "none", "E2": "full", "E3": "far", "E4": "last_hidden"}
    configured = config.model.global_layers_1based
    layers = list(range(1, 33)) if configured == "all" else list(configured)
    global_layers = list(range(1, 33)) if exp == "E0" else [8, 16, 24, 32]
    if layers != global_layers or config.model.feedback_mode != expected[exp]:
        raise ValueError(f"{exp}: global layers or feedback source differ from the experiment definition")
    if exp != "E0" and config.model.local_window != 256:
        raise ValueError(f"{exp}: this pilot uses the local window W=256")
    if exp in {"E2", "E3", "E4"} and config.model.feedback_rank != 128:
        raise ValueError(f"{exp}: this pilot uses feedback rank 128")


def validate(config):
    t = config.training
    if config.experiment.id not in {"E0", "E1", "E2", "E3", "E4"}:
        raise ValueError("Select one of the experiment=e0..e4 Hydra groups")
    if t.device not in {"cpu", "cuda"}:
        raise ValueError("Select device cpu or cuda")
    if config.action == "train":
        validate_experiment(config)
    if t.grad_passes != 1 or not 0 <= t.k3_per_block <= 10:
        raise ValueError("The pilot uses one differentiable pass with a 10-step K schedule")
    if min(t.seq_len, t.global_batch_sequences, t.micro_batch_sequences, t.log_interval) < 1:
        raise ValueError("Sequence length, batch sizes and log interval must be positive")
    if t.fixed_k is not None and t.fixed_k < 1:
        raise ValueError("Fixed K must be positive")
    if config.model.feedback_mode != "none" and t.fixed_k == 1 and config.action in {"train", "smoke"}:
        raise ValueError("Feedback training requires K>=2 so P, U and gates receive a gradient")
    if not 0 < t.warmup_fraction <= 1 or t.target_max_input_tokens < 1 or t.profile_warmup_steps < 0:
        raise ValueError("Invalid warmup, token cap or profile warmup count")
    if not 0 <= t.save_margin_seconds < t.max_wall_seconds:
        raise ValueError("Wall cap must exceed the checkpoint save margin")
    if t.dtype not in {"fp32", "bf16"} or config.inference.dtype not in {"fp32", "bf16"}:
        raise ValueError("Select dtype fp32 or bf16")
    if config.model.attention_backend == "flash_attn2" and t.device != "cuda" and config.action in {
        "train", "smoke", "evaluate", "benchmark", "generate"
    }:
        raise ValueError("Use model.attention_backend=dense for short CPU correctness checks")
