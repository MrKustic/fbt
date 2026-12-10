"""Validation shared by the Hydra entry points."""

from pathlib import Path

from omegaconf import OmegaConf


def save_config(config, path):
    Path(path).write_text(OmegaConf.to_yaml(config, resolve=True))


def validate(config):
    t = config.training
    if config.experiment.id not in {"E0", "E1", "E2", "E3", "E4"}:
        raise ValueError("Select one of the experiment=e0..e4 Hydra groups")
    if t.grad_passes != 1 or not 0 <= t.k3_per_block <= 10:
        raise ValueError("The pilot uses one differentiable pass with a 10-step K schedule")
    if min(t.seq_len, t.global_batch_sequences, t.micro_batch_sequences, t.log_interval) < 1:
        raise ValueError("Sequence length, batch sizes and log interval must be positive")
    if t.fixed_k is not None and t.fixed_k < 1:
        raise ValueError("Fixed K must be positive")
    if config.model.feedback_mode != "none" and t.fixed_k == 1 and config.action in {"train", "smoke"}:
        raise ValueError("Feedback training requires K>=2 so P, U and gates receive a gradient")
    if not 0 <= t.save_margin_seconds < t.max_wall_seconds:
        raise ValueError("Wall cap must exceed the checkpoint save margin")
    if t.dtype not in {"fp32", "bf16"} or config.inference.dtype not in {"fp32", "bf16"}:
        raise ValueError("Select dtype fp32 or bf16")
    if config.model.attention_backend == "flash_attn2" and t.device != "cuda" and config.action in {
        "train", "smoke", "evaluate", "benchmark", "generate"
    }:
        raise ValueError("Use model.attention_backend=dense for short CPU correctness checks")
