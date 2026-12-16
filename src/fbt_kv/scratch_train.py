"""Scratch-specific dev scoring, throughput estimates and run summaries."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from .budget import budget_for, schedule_for
from .config import is_temporal
from .data import write_json
from .packed import verify_packed


def protocol_for(config, budget):
    cfg = config.training
    model = config.model
    training_keys = ("seed", "dtype", "seq_len", "global_batch_sequences", "grad_passes", "fixed_k",
                     "k3_per_block", "peak_lr", "feedback_lr_multiplier", "adam_betas", "adam_eps",
                     "weight_decay", "clip_grad_norm", "warmup_fraction", "decay_fraction", "min_lr_ratio",
                     "dev_interval", "dev_exact_windows")
    model_keys = ("local_window", "feedback_rank", "gate_init", "projection_init_std", "attention_backend",
                  "far_backend", "checkpoint_layers", "loss_chunk_size")
    training = OmegaConf.to_container(cfg, resolve=True)
    settings = OmegaConf.to_container(model, resolve=True)
    return {"training": {key: training[key] for key in training_keys},
            "model": {key: settings[key] for key in model_keys},
            "budget": {key: value for key, value in asdict(budget).items() if key != "accumulation"},
            "scheduler": asdict(schedule_for(cfg, budget)), "schedule_version": "scratch-cosine-v1"}


def differences(saved, current, prefix=""):
    if isinstance(saved, dict) and isinstance(current, dict):
        missing = {f"{prefix}{key}": (saved.get(key), current.get(key))
                   for key in saved.keys() ^ current.keys()}
        for key in saved.keys() & current.keys():
            missing.update(differences(saved[key], current[key], f"{prefix}{key}."))
        return missing
    return {} if saved == current else {prefix.rstrip("."): (saved, current)}


def preflight(config):
    if is_temporal(config):
        from .temporal_assets import verify_temporal as verify_assets
    else:
        from .scratch_assets import verify_assets
    assets = verify_assets(config.assets)
    manifest = verify_packed(config, assets)
    if config.training.init_checkpoint:
        from .pretrained import load_e0_checkpoint
        _, origin = load_e0_checkpoint(config.training.init_checkpoint, assets,
                                       manifest.get("excluded_train_manifest_sha256"))
        print(json.dumps({"parent": origin}))
    budget = budget_for(config.training)
    cfg = config.training
    seconds = cfg.max_wall_seconds * 0.85
    print(json.dumps({"profile": config.profile, "experiment": config.experiment.id,
                      "world_size": cfg.world_size, "budget": asdict(budget), "scheduler": asdict(schedule_for(cfg, budget)),
                      "train_input_tokens_available": manifest["sets"]["train"]["input_tokens"],
                      "dev_target_tokens_available": manifest["sets"]["dev"]["target_tokens"],
                      "usable_wall_seconds": seconds, "required_node_input_tokens_per_second": budget.effective / seconds},
                     indent=2))


@torch.inference_mode()
def validate_dev(config, model, corpus, rank, world, device, *, final=False):
    from .evaluate import score_batch
    from .train import _restore_rng, _rng

    cfg = config.training
    total_windows = min(len(corpus), (config.data.dev_input_tokens + corpus.length - 1) // corpus.length)
    if is_temporal(config):
        total_windows = len(corpus) if final else min(cfg.quick_dev_windows, len(corpus))
    methods = [("parallel", 1 if model.mode == "none" else 4, total_windows)]
    if model.mode != "none" and not is_temporal(config):
        methods.append(("exact", 1, min(total_windows, cfg.dev_exact_windows)))
    rng = _rng(device)
    was_training = model.training
    model.eval()
    results = {}
    try:
        for method, k, count in methods:
            totals = torch.zeros(4, dtype=torch.float64, device=device)
            indices = range(rank, count, world)
            for offset in range(0, len(indices), cfg.micro_batch_sequences):
                batch_indices = indices[offset:offset + cfg.micro_batch_sequences]
                inputs, labels, mask, _ = corpus.batch(batch_indices, device)
                with torch.autocast(device.type, torch.bfloat16, enabled=cfg.dtype == "bf16", cache_enabled=False):
                    nll, _ = score_batch(model, inputs, labels, 0, corpus.length, method, k, 0)
                scores = (nll * mask).sum(1, dtype=torch.float64)
                targets_per_row = mask.sum(1)
                totals[:2] += torch.stack((scores.sum(), targets_per_row.sum()))
                if is_temporal(config):
                    quick = sum(i < cfg.quick_dev_windows for i in batch_indices)
                    totals[2:] += torch.stack((scores[:quick].sum(), targets_per_row[:quick].sum()))
            if world > 1:
                dist.all_reduce(totals)
            nll_sum, targets, quick_sum, quick_targets = totals.tolist()
            if not torch.isfinite(totals).all() or targets <= 0:
                raise ValueError("Nonfinite dev NLL or empty validation set")
            results[f"parallel_K{k}" if method == "parallel" else "exact"] = {
                "nll": nll_sum / targets, "nll_sum": nll_sum, "target_tokens": int(targets), "windows": count,
                **({"quick_nll": quick_sum / quick_targets, "window_ids": [0, count]} if quick_targets else {}),
            }
    finally:
        model.train(was_training)
        _restore_rng(rng, device)
    return results


def profile_estimate(cfg, budget, rows, elapsed, setup, warmup):
    seconds = sum(row["step_seconds"] for row in rows)
    throughput = len(rows) * budget.batch_tokens / seconds if seconds else None
    usable = cfg.max_wall_seconds * 0.85
    attainable = min(budget.steps, int(usable * throughput / budget.batch_tokens)) if throughput else None
    return {"budget": asdict(budget), "measured_steps": len(rows), "warmup_steps": cfg.profile_warmup_steps,
            "timed_update_seconds": seconds, "timed_warmup_seconds": warmup, "setup_seconds": setup,
            "other_host_seconds": max(0, elapsed - setup - warmup - seconds),
            "validation_seconds": None, "checkpoint_seconds": None,
            "excluded_costs": ["dev validation", "checkpoint writing"],
            "measured_node_input_tokens_per_second": throughput, "wall_reserve_fraction": 0.15,
            "usable_wall_seconds": usable, "required_node_input_tokens_per_second": budget.effective / usable,
            "attainable_full_steps": attainable,
            "remaining_steps_in_next_allocation": budget.steps - attainable if attainable is not None else None,
            "flops": None}


def report_run(run, out):
    run, out = Path(run), Path(out)
    status = json.loads((run / "status.json").read_text())
    environment = json.loads((run / "environment.json").read_text())
    last, last_dev = None, None
    metrics = run / "metrics.jsonl"
    if metrics.exists():
        with metrics.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["optimizer_step"] > status.get("optimizer_step", 0):
                    break
                last = row
                if row.get("dev"):
                    last_dev = {"optimizer_step": row["optimizer_step"], **row["dev"]}
    result = {"run": str(run), "status": status, "environment": environment, "last_metrics": last, "dev": last_dev,
              "flops": None}
    if (run / "profile.json").is_file():
        result["profile"] = json.loads((run / "profile.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", result)
    print(json.dumps({"status": status, "dev": last_dev}, indent=2))
