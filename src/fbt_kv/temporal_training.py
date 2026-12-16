"""Protocol identity and optimizer groups specific to continued TR training."""
import hashlib
import json

import torch
from omegaconf import OmegaConf

from .pretrained import digest


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def common_protocol(config, budget, manifest_hash, assets):
    cfg = config.training
    common = {key: value for key, value in OmegaConf.to_container(cfg, resolve=True).items()
              if key not in {"fixed_k", "grad_passes", "resume", "max_wall_seconds", "stop_after_steps",
                             "measure_steps", "save_margin_seconds", "profile_warmup_steps", "log_interval"}}
    return {"version": "temporal-v1", "training": common, "effective": budget.effective,
            "model": OmegaConf.to_container(config.model, resolve=True),
            "assets": assets["sha256"], "manifest": manifest_hash,
            "windows": [0, budget.required_sequences], "dev": config.data.dev_input_tokens,
            "test": config.data.test_input_tokens}


def code_hash():
    from pathlib import Path
    root = Path(__file__).parent
    files = [*root.glob("*.py"), *root.glob("conf/**/*.yaml")]
    return signature({str(p.relative_to(root)): digest(p) for p in sorted(files)})


def optimizer_groups(model, cfg):
    backbone = list(model.llama.parameters())
    groups = []
    for decay in (True, False):
        params = [p for p in backbone if (p.ndim >= 2) == decay]
        groups.append({"params": params, "label": "backbone", "lr": cfg.peak_lr,
                       "weight_decay": cfg.weight_decay if decay else 0.})
    if hasattr(model, "tr"):
        tr = model.tr
        for label, params, lr in (("read_write", [tr.r_a, tr.r_b, tr.s], cfg.tr_read_lr),
                                  ("gamma", [tr.gamma], cfg.tr_gain_lr),
                                  ("matrix", [tr.matrix], cfg.tr_matrix_lr),
                                  ("delta", [tr.delta], cfg.tr_delta_lr)):
            if params[0] is not None:
                groups.append({"params": params, "label": label, "lr": lr, "weight_decay": 0.})
    ids = [id(p) for group in groups for p in group["params"]]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Temporal AdamW groups must partition trainable parameters")
    return groups


@torch.no_grad()
def diagnostics(model, optimizer):
    tr = model.tr
    values = dict(model.diagnostics)
    for name in ("r_a", "r_b", "s"):
        vector = getattr(tr, name)
        values[name + "_attention"] = vector[::2]
        values[name + "_mlp"] = vector[1::2]
    values["gamma_rms"] = tr.gamma.square().mean().sqrt()
    if tr.matrix is not None:
        values["matrix_distance_to_identity"] = tr.matrix.norm()
    if tr.delta is not None:
        values["delta_rms"] = tr.delta.square().mean(-1).sqrt()
    for group in optimizer.param_groups:
        if group["label"] != "backbone":
            norms = [p.grad.norm() for p in group["params"]]
            values["grad_norm_" + group["label"]] = torch.stack(norms).norm()
    if not torch.isfinite(torch.cat([value.flatten() for value in values.values()])).all():
        raise FloatingPointError("Nonfinite TR diagnostic")
    return {key: value.cpu().tolist() for key, value in values.items()}
