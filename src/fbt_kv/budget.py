"""One fixed optimizer horizon for a scratch run, independent of wall time."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    requested: int
    effective: int
    discarded: int
    steps: int
    batch_tokens: int
    required_sequences: int
    accumulation: int

    def require(self, available_sequences):
        if available_sequences < self.required_sequences:
            available = available_sequences * (self.effective // self.required_sequences)
            raise ValueError(f"Insufficient train corpus: {available:,} available input tokens; "
                             f"{self.effective:,} required ({self.required_sequences:,} windows)")


def budget_for(cfg, world_size=None):
    world = cfg.world_size if world_size is None else world_size
    if world not in (1, 2, 4):
        raise ValueError("Scratch uses 1 or 4 ranks (2 supported for distributed smoke tests)")
    unit = world * cfg.micro_batch_sequences
    batch = cfg.global_batch_sequences
    length = cfg.seq_len
    requested = cfg.target_input_tokens
    if any(type(n) is not int or n < 1 for n in (requested, batch, length, unit)):
        raise ValueError("Target input tokens, sequence length and batch sizes must be positive integers")
    if batch % unit:
        raise ValueError("Global batch must be divisible by world size × per-rank microbatch")
    batch_tokens = batch * length
    steps, discarded = divmod(requested, batch_tokens)
    if not steps:
        raise ValueError(f"Target must include at least one full optimizer batch ({batch_tokens:,} tokens)")
    return Budget(requested, steps * batch_tokens, discarded, steps, batch_tokens, steps * batch, batch // unit)


@dataclass(frozen=True)
class Schedule:
    steps: int
    warmup: int
    decay: int
    min_ratio: float

    def factor(self, index):
        update = min(index + 1, self.steps)
        if update <= self.warmup:
            return update / self.warmup
        decay_start = self.steps - self.decay
        if update <= decay_start:
            return 1.0
        progress = (update - decay_start) / self.decay
        return self.min_ratio + (1 - self.min_ratio) * (1 + math.cos(math.pi * progress)) / 2


def schedule_for(cfg, budget):
    warmup = math.ceil(budget.steps * cfg.warmup_fraction)
    decay = min(budget.steps - warmup, math.ceil(budget.steps * cfg.decay_fraction))
    return Schedule(budget.steps, warmup, decay, cfg.min_lr_ratio)
