"""Validation shared by the Hydra entry points."""

from pathlib import Path

from omegaconf import OmegaConf


def is_scratch(config):
    return config.get("profile") == "scratch135"


def is_temporal(config):
    return config.get("profile") == "temporal135"


def uses_packed_corpus(config):
    return is_scratch(config) or is_temporal(config)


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


TEMPORAL_IDS = ("T0", "T1", "T2", "T4", "T6")


def validate_experiment(config):
    if is_temporal(config):
        if (config.experiment.id not in TEMPORAL_IDS or config.model.global_layers_1based != "all"
                or config.model.feedback_mode != "none" or config.model.tiny):
            raise ValueError("Temporal requires T0/T1/T2/T4/T6 with all-global attention and no legacy feedback")
        return
    if config.model.tiny:
        return
    exp = config.experiment.id
    expected = {"E0": "none", "E1": "none", "E2": "full", "E3": "far", "E4": "last_hidden"}
    configured = config.model.global_layers_1based
    depth = 30 if is_scratch(config) else 32
    layers = list(range(1, depth + 1)) if configured == "all" else list(configured)
    global_layers = list(range(1, depth + 1)) if exp == "E0" else [8, 16, 24, depth]
    if layers != global_layers or config.model.feedback_mode != expected[exp]:
        raise ValueError(f"{exp}: global layers or feedback source differ from the experiment definition")
    if exp != "E0" and config.model.local_window != 256:
        raise ValueError(f"{exp}: this pilot uses the local window W=256")
    if not is_scratch(config) and exp in {"E2", "E3", "E4"} and config.model.feedback_rank != 128:
        raise ValueError(f"{exp}: this pilot uses feedback rank 128")


def validate(config):
    t = config.training
    if is_temporal(config):
        validate_experiment(config)
        if config.experiment.id == "T0":
            if (t.fixed_k, t.grad_passes) != (1, 1):
                raise ValueError("T0 requires K=G=1")
        elif type(t.fixed_k) is not int or type(t.grad_passes) is not int or not 2 <= t.grad_passes <= t.fixed_k:
            raise ValueError("Temporal requires 2 <= G <= K")
        if (t.init_checkpoint or config.data.exclude_train_dir or
                min(t.tr_read_lr, t.tr_gain_lr, t.tr_matrix_lr, t.tr_delta_lr,
                    t.quick_dev_windows, t.diagnostic_interval) <= 0):
            raise ValueError("Invalid temporal initialization, LR or diagnostics")
        if config.inference.intervention not in {"none", "carry_off", "delta_off"}:
            raise ValueError("Unknown temporal intervention")
    elif config.experiment.id not in {"E0", "E1", "E2", "E3", "E4"}:
        raise ValueError("Select one of the experiment=e0..e4 Hydra groups")
    if t.device not in {"cpu", "cuda"}:
        raise ValueError("Select device cpu or cuda")
    if config.action == "train" or is_scratch(config):
        validate_experiment(config)
    if not is_temporal(config) and (t.grad_passes != 1 or not 0 <= t.k3_per_block <= 10):
        raise ValueError("The pilot uses one differentiable pass with a 10-step K schedule")
    if min(t.seq_len, t.global_batch_sequences, t.micro_batch_sequences, t.log_interval) < 1:
        raise ValueError("Sequence length, batch sizes and log interval must be positive")
    if t.fixed_k is not None and t.fixed_k < 1:
        raise ValueError("Fixed K must be positive")
    if config.model.feedback_mode != "none" and t.fixed_k == 1 and config.action in {"train", "smoke"}:
        raise ValueError("Feedback training requires K>=2 so P, U and gates receive a gradient")
    if not 0 <= t.warmup_fraction <= 1 or t.profile_warmup_steps < 0:
        raise ValueError("Invalid warmup, token cap or profile warmup count")
    if uses_packed_corpus(config):
        from .budget import budget_for

        if (config.model.tiny or config.data.tiny or t.pilot_plan is not None or t.profile
                or t.extend_to_time_cap or t.target_max_input_tokens is not None
                or t.lr_backbone is not None or t.lr_feedback is not None):
            raise ValueError("Packed training requires its own budget and LR settings without tiny, pilot or wall-time extension")
        budget_for(t)
        if not (0 <= t.decay_fraction <= 1 and 0 < t.min_lr_ratio <= 1
                and t.peak_lr > 0 and t.feedback_lr_multiplier > 0
                and t.resume_interval >= 1 and t.dev_interval >= 1 and t.dev_exact_windows >= 1
                and t.seq_len <= 8192):
            raise ValueError("Invalid scratch135 scheduler, checkpoint, validation or context settings")
        if t.stop_after_steps is not None and (type(t.stop_after_steps) is not int or t.stop_after_steps < 1):
            raise ValueError("Scratch stop_after_steps must be a positive optimizer step")
        if t.measure_steps is not None and (t.measure_steps < 1 or t.resume or t.stop_after_steps is not None):
            raise ValueError("Profiling needs positive measured steps and a fresh output directory")
        if config.action in {"train", "check"} and t.seq_len > 512 and (
            t.device != "cuda" or t.dtype != "bf16" or config.model.attention_backend != "flash_attn2"
        ):
            raise ValueError("Training at long context requires CUDA BF16 with FlashAttention 2")
    elif t.target_max_input_tokens < 1 or not t.warmup_fraction:
        raise ValueError("Invalid pilot token cap")
    if not 0 <= t.save_margin_seconds < t.max_wall_seconds:
        raise ValueError("Wall cap must exceed the checkpoint save margin")
    if t.dtype not in {"fp32", "bf16"} or config.inference.dtype not in {"fp32", "bf16"}:
        raise ValueError("Select dtype fp32 or bf16")
    if config.model.attention_backend == "flash_attn2" and t.device != "cuda" and config.action in {
        "train", "smoke", "evaluate", "benchmark", "generate"
    }:
        raise ValueError("Use model.attention_backend=dense for short CPU correctness checks")
