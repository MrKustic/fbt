"""Fixed globally indexed batches, G=1 training, durable checkpoints."""

import fcntl
import hashlib
import json
import math
import os
import platform
import random
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from .config import is_temporal, uses_packed_corpus, save_config, training_protocol, validate, validate_experiment
from .data import Corpus, append_jsonl, rank_ids, write_json
from .pretrained import asset_manifest, build_model, digest, load_e0_checkpoint


def k_for_step(step, seed, mode, fixed=None, k3_per_block=1):
    if mode == "none":
        return 1
    if fixed is not None:
        return fixed
    block, offset = divmod(step, 10)
    long_passes = random.Random((seed << 32) + block).sample(range(10), k3_per_block)
    return 3 if offset in long_passes else 2


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False


def device_for(config):
    require_slurm = not uses_packed_corpus(config) or config.training.require_slurm
    if config.training.device == "cuda" and require_slurm and not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("CUDA runs must be launched via Slurm (srun or sbatch)")
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if config.training.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Slurm task has no visible compatible CUDA device")
        torch.cuda.set_device(device)
    return device


def memory(device):
    if device.type != "cuda":
        return {"allocated_bytes": None, "reserved_bytes": None,
                "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {"allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def optimizer_for(model, cfg, device):
    if "tr_read_lr" in cfg:
        from .temporal_training import optimizer_groups
        return torch.optim.AdamW(optimizer_groups(model, cfg), betas=tuple(cfg.adam_betas),
                                 eps=cfg.adam_eps, fused=device.type == "cuda")
    groups = {}
    for key, parameter in model.named_parameters():
        label = "feedback" if key.startswith("feedback.") else "backbone"
        decay = parameter.ndim >= 2
        groups.setdefault((label, decay), []).append(parameter)
    if "peak_lr" in cfg:
        rates = {"backbone": cfg.peak_lr, "feedback": cfg.peak_lr * cfg.feedback_lr_multiplier}
    else:
        rates = {label: cfg[f"lr_{label}"] for label in ("backbone", "feedback")}
    options = [
        {"params": parameters, "lr": rates[label], "label": label,
         "weight_decay": cfg.weight_decay if decay else 0.0}
        for (label, decay), parameters in groups.items()
    ]
    return torch.optim.AdamW(options, betas=tuple(cfg.adam_betas), eps=cfg.adam_eps,
                             fused=device.type == "cuda")


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _rng(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(rng, device):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def _store_snapshot(out, state, meta, config, tag, base_snapshot=None):
    target = out / f"{tag}.pt"
    if base_snapshot:
        link = target.with_suffix(".pt.tmp")
        link.unlink(missing_ok=True)
        os.link(base_snapshot, link)
        link.replace(target)
    else:
        export_dtype = torch.bfloat16 if not uses_packed_corpus(config) and config.inference.dtype == "bf16" else None
        weights, storages = {}, {}
        for name, tensor in state.items():
            key = (tensor.device, tensor.data_ptr(), tensor.shape, tensor.stride())
            if key not in storages:
                storages[key] = tensor.detach().to(device="cpu", dtype=export_dtype if tensor.is_floating_point() else None)
            weights[name] = storages[key]
        atomic_save({"weights": weights, "meta": meta,
                     "config": OmegaConf.to_container(config, resolve=True)}, target)
    return target


def _environment(device):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for name in ("torch", "transformers", "flash-attn", "hydra-core", "numpy", "huggingface-hub"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    gpu_info = None
    if device.type == "cuda":
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        gpu_info = result.stdout.strip().splitlines()
    return {"git": commit.stdout.strip(), "command": sys.argv, "python": platform.python_version(),
            "platform": platform.platform(), "torch_cuda": torch.version.cuda, "versions": versions,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_info": gpu_info, "nccl": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
            "slurm_job_id": os.getenv("SLURM_JOB_ID")}


def _profile_runtime(device):
    from importlib.metadata import PackageNotFoundError, version

    try:
        flash_version = version("flash-attn")
    except PackageNotFoundError:
        flash_version = None
    gpu = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {"git": commit.stdout.strip() or None,"gpu": None if gpu is None else gpu.name,
            "gpu_memory_bytes": None if gpu is None else gpu.total_memory,
            "compute_capability": None if gpu is None else [gpu.major, gpu.minor],
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "flash_attn": flash_version}


def _rewind_metrics(path, step, run_id):
    """Keep the durable prefix when a job dies between checkpoints."""
    if not path.exists():
        return
    rows = []
    with path.open() as stream:
        for i, line in enumerate(stream):
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row.get("run_id") not in (run_id, None):
                raise ValueError(f"Run ID differs at {path}:{i + 1}; resume in a new directory")
            if row["optimizer_step"] <= step:
                if rows and row["optimizer_step"] <= rows[-1]["optimizer_step"]:
                    raise ValueError(f"Non-monotonic checkpoint history at {path}:{i + 1}")
                rows.append(row)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


def _training_target(config, corpus, manifest_hash, revision, world, runtime, protocol):
    cfg = config.training
    batch_tokens = corpus.length * cfg.global_batch_sequences
    target = cfg.target_input_tokens
    plan = None
    if cfg.pilot_plan:
        plan = json.loads(Path(cfg.pilot_plan).read_text())
        target = plan["target_input_tokens"]
        profile = plan["profiles"][config.experiment.id]
        expected = {"world_size": world, "micro_batch_sequences": cfg.micro_batch_sequences,
                    "attention_backend": config.model.attention_backend, "far_backend": config.model.far_backend,
                    "manifest_sha256": manifest_hash, "revision": revision, "seed": cfg.seed,
                    "global_batch_sequences": cfg.global_batch_sequences, "seq_len": cfg.seq_len,
                    "dtype": cfg.dtype, "k3_per_block": cfg.k3_per_block,
                    "checkpoint_layers": config.model.checkpoint_layers,
                    "loss_chunk_size": config.model.loss_chunk_size, "protocol": protocol, "runtime": runtime}
        differences = {k: (profile.get(k), v) for k, v in expected.items() if profile.get(k) != v}
        if differences or cfg.fixed_k is not None or cfg.profile:
            raise ValueError(f"Run differs from calibrated pilot settings: {differences}")
    elif not (config.model.tiny or cfg.profile or config.action == "smoke"):
        raise ValueError("Main training requires training.pilot_plan from the matched preflight")
    if not target or target % batch_tokens or target > min(cfg.target_max_input_tokens, len(corpus) * corpus.length):
        raise ValueError("Target must be a positive whole number of global batches within the common corpus and cap")
    total_steps = target // batch_tokens
    warmup = max(1, math.ceil(total_steps * cfg.warmup_fraction))
    if plan and (plan["warmup_steps"] != warmup or plan["optimizer_steps"] != total_steps):
        raise ValueError("Step count or warmup differs from calibrated pilot")
    return total_steps, warmup, batch_tokens


def train(config, *, stop_after_steps=None):
    cfg = config.training
    out = Path(config.out)
    device = device_for(config)
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    if uses_packed_corpus(config):
        validate(config)
        if stop_after_steps is None:
            stop_after_steps = cfg.stop_after_steps
        if world != cfg.world_size:
            raise ValueError(f"Launcher started {world} processes, training.world_size={cfg.world_size}")
        if cfg.resume and Path(cfg.resume).resolve() != (out / "resume.pt").resolve():
            raise ValueError("Scratch resumes must use the original run directory and its resume.pt")
    lock = None
    previous = {}
    ready = False
    try:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            lock = (out / ".train.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Training already owns {out}") from exc
            markers = ("metrics.jsonl", "status.json", "resume.pt") if uses_packed_corpus(config) else ("metrics.jsonl",)
            if any((out / marker).exists() for marker in markers) and not cfg.resume:
                raise FileExistsError("Use a new run directory or provide training.resume")
        ready = True
        if world > 1:
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                    device_id=device if device.type == "cuda" else None)
        interrupts = [False]
        previous = {sig: signal.signal(sig, lambda *_: interrupts.__setitem__(0, True))
                    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
        return _train(config, device, world, rank, out, interrupts, stop_after_steps)
    except BaseException as exc:
        if rank == 0 and ready and not (uses_packed_corpus(config) and cfg.resume and isinstance(exc, ValueError)):
            import traceback
            write_json(out / "status.json", {"status": "error", "reason": str(exc),
                                              "traceback": traceback.format_exc()})
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            if lock is not None:
                lock.close()


def _train(config, device, world, rank, out, interrupts, stop_after_steps):
    start_time = time.monotonic()
    cfg = config.training
    exp = config.experiment.id
    packed = uses_packed_corpus(config)
    temporal = is_temporal(config)
    measuring = packed and cfg.measure_steps is not None
    profiling = cfg.profile or measuring
    validate_experiment(config)
    seed_all(cfg.seed, device)
    runtime = _profile_runtime(device)
    initial_backbone = None
    if packed:
        from .budget import budget_for, schedule_for
        from .packed import PackedCorpus, verify_packed
        from .scratch_assets import initialization, verify_assets
        from .scratch_train import differences, profile_estimate, protocol_for, validate_dev

        budget = budget_for(cfg, world)
        lr_schedule = schedule_for(cfg, budget)
        total_steps, warmup, batch_tokens = budget.steps, lr_schedule.warmup, budget.batch_tokens
        if measuring and cfg.profile_warmup_steps + cfg.measure_steps > total_steps:
            raise ValueError("Token horizon is shorter than profiling warmup plus measured steps")
        if temporal:
            from .temporal_assets import verify_temporal as verify_assets
            from .temporal_training import code_hash, common_protocol, diagnostics, signature as hash_protocol
        assets = verify_assets(config.assets)
        verification = [None]
        if rank == 0:
            try:
                verify_packed(config, assets)
            except (OSError, ValueError, KeyError) as exc:
                verification[0] = str(exc)
        if world > 1:
            dist.broadcast_object_list(verification, src=0)
        if verification[0]:
            raise ValueError(verification[0])
        corpus = PackedCorpus(config.data.prepared_dir, length=cfg.seq_len)
        dev_corpus = PackedCorpus(config.data.prepared_dir, split="dev", length=cfg.seq_len)
        budget.require(len(corpus))
        if temporal:
            init = {"scheme": "pretrained Base", "sha256": assets["sha256"]["model.safetensors"]}
            protocol = common_protocol(config, budget, digest(corpus.manifest_path), assets)
        else:
            init = initialization(assets, cfg.seed)
            protocol = protocol_for(config, budget)
        model_identity = {"assets": assets, "initialization": init}
        if cfg.init_checkpoint:
            initial_backbone, origin = load_e0_checkpoint(
                cfg.init_checkpoint, assets, corpus.manifest.get("excluded_train_manifest_sha256")
            )
            model_identity["initialization"] = {
                "scheme": "strict E0 backbone transfer", "parent": origin, "feedback_seed": cfg.seed,
            }
            protocol["parent"] = origin
    else:
        corpus = Corpus(config.data.prepared_dir)
        assets = {"revision": "tiny-random"} if config.model.tiny else asset_manifest(config.model.local_model_path)
        if corpus.length != cfg.seq_len or (not config.model.tiny and corpus.tokenizer_revision != assets["revision"]):
            raise ValueError("Training sequence length or tokenizer revision differs from the prepared data")
        protocol = training_protocol(config)
        total_steps, warmup, batch_tokens = _training_target(
            config, corpus, digest(corpus.manifest_path), assets["revision"], world, runtime, protocol,
        )
    manifest_hash = digest(corpus.manifest_path)
    comparison_signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    ids_args = (cfg.global_batch_sequences, cfg.micro_batch_sequences, world, rank)
    rank_ids(0, *ids_args)
    signature = {"model": OmegaConf.to_container(config.model, resolve=True),
                 "seed": cfg.seed, "world_size": world, "manifest_sha256": manifest_hash,
                 "revision": assets["revision"], "target_steps": total_steps,
                 "optimizer": {name: OmegaConf.to_container(cfg, resolve=True)[name] for name in (
                     "dtype", "lr_backbone", "lr_feedback", "adam_betas", "adam_eps", "weight_decay",
                     "clip_grad_norm", "global_batch_sequences", "micro_batch_sequences",
                     "fixed_k", "k3_per_block")}, "warmup": warmup}
    if packed:
        for key in ("tiny", "tiny_llama", "local_model_path", "revision"):
            del signature["model"][key]
        for key in ("lr_backbone", "lr_feedback"):
            del signature["optimizer"][key]
        signature.update(profile=config.profile, identity=model_identity, protocol=protocol,
                         budget=asdict(budget), data_seed=config.data.seed,
                         dev_input_tokens=config.data.dev_input_tokens, device=device.type)
    if temporal:
        signature.update(variant=exp, grad_passes=cfg.grad_passes, code_hash=code_hash())
    resume = torch.load(cfg.resume, map_location="cpu", weights_only=False, mmap=packed) if cfg.resume else None
    if resume and resume["signature"] != signature:
        if packed:
            raise ValueError(f"Incompatible {config.profile} resume: {differences(resume['signature'], signature)}")
        raise ValueError("Resume must use the same resolved model, optimizer, data, schedule and world size")
    if packed and resume and resume["step"] >= total_steps:
        raise ValueError("Scratch run already reached its input-token budget")
    if packed:
        saved_assets = resume["signature"]["identity"]["assets"] if resume else assets
        model = build_model(config, weights=resume["weights"] if resume else None, scratch_identity=saved_assets,
                            initial_backbone=None if resume else initial_backbone,
                            initial_gain=resume["meta"].get("initial_gain") if temporal and resume else None)
        del initial_backbone
    else:
        model = build_model(config, weights=resume["weights"] if resume else None)
    model = model.to(device)
    model.train()
    optimizer = optimizer_for(model, cfg, device)
    lr_factor = lr_schedule.factor if packed else lambda i: min(1.0, (i + 1) / warmup)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    step, forward_tokens, seen_targets, prior_elapsed = 0, 0, 0, 0
    mix_counts = Counter()
    run_id = (resume or {}).get("run_id") or uuid4().hex
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        schedule.load_state_dict(resume["scheduler"])
        step = resume["step"]
        if packed and (resume["next_sample_index"] != step * cfg.global_batch_sequences
                        or resume["seen_targets"] != step * batch_tokens or schedule.last_epoch != step):
            raise ValueError("Scratch resume cursor, target count or scheduler index disagrees with optimizer step")
        forward_tokens, seen_targets = resume["forward_tokens"], resume["seen_targets"]
        prior_elapsed = resume["elapsed"]
        mix_counts.update(resume["source_counts"])
        _restore_rng(resume["rng"][rank], device)
    clipped = (resume or {}).get("clipped_steps", 0)
    validation_seconds = (resume or {}).get("validation_seconds", 0.)
    checkpoint_seconds = (resume or {}).get("checkpoint_seconds", 0.)
    if temporal:
        fingerprint = resume["meta"]["initial_fingerprint"] if resume else model.initial_fingerprint
    del resume
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      broadcast_buffers=False) if world > 1 else model
    packed_meta = {}
    if packed:
        packed_meta = {"profile": config.profile, "identity": model_identity, "parameters": model.parameter_report,
                        "budget": asdict(budget), "flops": None}
    if temporal:
        packed_meta.update(git=runtime["git"], initial_gain=getattr(model, "initial_gain", None), initial_fingerprint=fingerprint,
                           variant_signature=hash_protocol(signature), comparison_signature=comparison_signature,
                           code_hash=signature["code_hash"], experiment=exp, run_id=run_id,
                           window_ids={"start": 0, "stop": budget.required_sequences})
    if rank == 0:
        if cfg.resume:
            _rewind_metrics(out / "metrics.jsonl", step, run_id)
        save_config(config, out / "config.yaml")
        write_json(out / "environment.json", {**_environment(device), **packed_meta,
                                               **({} if packed else {"pretrained": assets}),
                                               "train_manifest_sha256": manifest_hash})
        write_json(out / "status.json", {"status": "running", "optimizer_step": step, "run_id": run_id,
                                          "target_input_tokens": total_steps * batch_tokens})

    checkpoint_steps = {max(1, math.ceil(total_steps * frac)) for frac in cfg.checkpoint_fractions} | {total_steps}
    limit = total_steps if packed else min(len(corpus) // cfg.global_batch_sequences,
                                            cfg.target_max_input_tokens // batch_tokens)
    if not cfg.extend_to_time_cap or profiling:
        limit = total_steps
    if measuring:
        limit = cfg.profile_warmup_steps + cfg.measure_steps
    if stop_after_steps is not None:
        limit = min(limit, stop_after_steps)
    saved_step = -1
    profile_rows = []
    setup_seconds = time.monotonic() - start_time
    profile_warmup_seconds = 0.0
    if temporal and not profiling and not cfg.resume:
        started = time.monotonic()
        initial_dev = validate_dev(config, model, dev_corpus, rank, world, device)
        validation_seconds += time.monotonic() - started
        if rank == 0:
            append_jsonl(out / "metrics.jsonl", {"optimizer_step": 0, "input_tokens_seen": 0, "experiment": exp,
                         "run_id": run_id, "dev": initial_dev, "validation_seconds": validation_seconds,
                         "next_sample_index": 0, "forward_token_evaluations": 0, "supervised_target_tokens_seen": 0})
    stop_file = os.environ.get("FBT_STOP_FILE") if packed else None
    reason = "target_reached"

    def save_checkpoint(tag=None):
        nonlocal saved_step, checkpoint_seconds
        started = time.monotonic()
        elapsed = prior_elapsed + time.monotonic() - start_time
        rngs = [_rng(device)]
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, rngs[0])
            rngs = gathered
        if rank == 0:
            weights = model.state_dict()
            meta = {"experiment": exp, "step": step, "input_tokens_seen": step * batch_tokens,
                    "run_id": run_id, "checkpoint_id": f"{run_id}:{step}",
                    "comparison_signature": comparison_signature,
                    "seed": cfg.seed, "target_input_tokens": total_steps * batch_tokens,
                    "train_manifest_sha256": manifest_hash, "revision": assets["revision"],
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                    "elapsed_seconds": elapsed, "gpu_hours": elapsed * world / 3600 if device.type == "cuda" else 0,
                    "world_size": world, "source_counts": dict(mix_counts), **packed_meta}
            if packed:
                meta["training_status"] = "success" if step == total_steps else "partial"
            if tag:
                path = _store_snapshot(out, weights, meta, config, f"step_{step:06d}")
                if tag in {"equal_tokens", "time_cap"}:
                    _store_snapshot(out, weights, meta, config, tag, path)
            atomic_save({"weights": weights, "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                         "step": step, "forward_tokens": forward_tokens, "seen_targets": seen_targets,
                         "elapsed": elapsed, "source_counts": dict(mix_counts), "signature": signature,
                         "rng": rngs, "run_id": run_id, "clipped_steps": clipped,
                         "validation_seconds": validation_seconds, "checkpoint_seconds": checkpoint_seconds,
                         **({"next_sample_index": step * cfg.global_batch_sequences,
                             "config": OmegaConf.to_container(config, resolve=True), "meta": meta} if packed else {})},
                        out / "resume.pt")
            write_json(out / "checkpoint_status.json", {**meta, "tag": tag, "path": str(out / "resume.pt")})
        if world > 1:
            dist.barrier()
        saved_step = step
        checkpoint_seconds += time.monotonic() - started

    while step < limit:
        deadline = time.monotonic() - start_time >= cfg.max_wall_seconds - cfg.save_margin_seconds
        requested_stop = interrupts[0] or (stop_file and rank == 0 and Path(stop_file).exists())
        stop = torch.tensor([int(bool(requested_stop)), int(deadline)], device=device)
        if world > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        interrupted, timed_out = stop.tolist()
        if interrupted or timed_out:
            reason = "signal" if interrupted else "wall_budget"
            break

        microbatches = rank_ids(step, *ids_args)
        k = cfg.fixed_k if temporal else k_for_step(step, cfg.seed, model.mode, cfg.fixed_k, cfg.k3_per_block)
        diagnose = temporal and hasattr(model, "tr") and not profiling and (
            step == 0 or (step + 1) % cfg.diagnostic_interval == 0 or step + 1 == total_steps
        )
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.monotonic()
        lr = {group["label"]: group["lr"] for group in optimizer.param_groups}
        totals = torch.zeros(7, dtype=torch.float64, device=device)
        for j, indices in enumerate(microbatches):
            if temporal:
                model.collect_diagnostics = diagnose and j == 0 and rank == 0
            inputs, labels, mask, meta = corpus.batch(indices, device)
            synth = torch.tensor([m["source"] == "synthetic" for m in meta], device=device)
            context = wrapped.no_sync() if world > 1 and j + 1 < len(microbatches) else nullcontext()
            with context:
                with torch.autocast(device.type, torch.bfloat16, enabled=cfg.dtype == "bf16"):
                    loss, nll = wrapped(inputs, labels, mask, K=k)
                (loss / len(microbatches)).backward()
            counts = mask.sum(dim=1)
            row_nll = (nll * mask).sum(dim=1)
            totals += torch.stack((loss.detach() * len(indices), (row_nll * ~synth).sum(), (counts * ~synth).sum(),
                                   (row_nll * synth).sum(), (counts * synth).sum(), (~synth).sum(), synth.sum()))
        tr_stats = diagnostics(model, optimizer) if diagnose and rank == 0 else None
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if world > 1:
            dist.all_reduce(totals)
        sync(device)
        duration = time.monotonic() - tick
        if (measuring or temporal) and world > 1:
            longest = torch.tensor(duration, dtype=torch.float64, device=device)
            dist.all_reduce(longest, op=dist.ReduceOp.MAX)
            duration = float(longest)
        step += 1
        if temporal:
            clipped += int(float(grad) > cfg.clip_grad_norm)
            model.collect_diagnostics = False
        objective, natural_nll, natural_n, synth_nll, synth_n, nat_seq, synth_seq = totals.tolist()
        seen_targets += int(natural_n + synth_n)
        forward_tokens += k * batch_tokens
        first = (step - 1) * cfg.global_batch_sequences
        last = step * cfg.global_batch_sequences
        mix_counts.update(row["source"] for row in corpus.metadata[first:last])
        elapsed = prior_elapsed + time.monotonic() - start_time
        gates = [] if temporal else [p.detach() for p in model.feedback.gates.values()]
        dev = None
        if packed and not profiling and (step % cfg.dev_interval == 0 or step == total_steps):
            validation_start = time.monotonic()
            dev = validate_dev(config, model, dev_corpus, rank, world, device, final=step == total_steps)
            sync(device)
            validation_seconds += time.monotonic() - validation_start
        if measuring and step <= cfg.profile_warmup_steps:
            profile_warmup_seconds += duration
        log = step % cfg.log_interval == 0 or profiling or dev is not None or diagnose
        gpu_memory = memory(device) if log else {}
        if log and world > 1 and device.type == "cuda":
            peaks = torch.tensor([gpu_memory[key] for key in ("peak_allocated_bytes", "peak_reserved_bytes")],
                                 dtype=torch.long, device=device)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            gpu_memory["peak_allocated_bytes"], gpu_memory["peak_reserved_bytes"] = peaks.tolist()
        if rank == 0 and log:
            gate_values = torch.stack(gates).cpu().tolist() if gates else []
            row = {
                "experiment": exp, "seed": cfg.seed, "optimizer_step": step, "K": k, "run_id": run_id,
                "input_tokens_seen": step * batch_tokens, "supervised_target_tokens_seen": seen_targets,
                "forward_token_evaluations": forward_tokens, "loss": objective / cfg.global_batch_sequences,
                "natural_nll": natural_nll / natural_n if natural_n else None, "natural_targets": int(natural_n),
                "synthetic_nll": synth_nll / synth_n if synth_n else None, "synthetic_targets": int(synth_n),
                "natural_sequences": int(nat_seq), "synthetic_sequences": int(synth_seq),
                "lr_backbone": lr["backbone"], "lr_feedback": lr.get("feedback"), "grad_norm": float(grad),
                "step_seconds": duration, "input_tokens_per_second": batch_tokens / duration,
                "wall_seconds": elapsed, "gpu_hours": elapsed * world / 3600 if device.type == "cuda" else 0,
                "target_input_tokens": total_steps * batch_tokens, "source_counts": dict(mix_counts),
                "sample_index_start": first, "next_sample_index": last,
                "gates": {} if temporal else dict(zip(model.feedback.gates.keys(), gate_values)), **gpu_memory,
            }
            if packed:
                available = len(corpus) * corpus.length
                row.update(optimizer_steps=step, budget=asdict(budget), train_nll=row["natural_nll"], dev=dev,
                           grad_clipped=float(grad) > cfg.clip_grad_norm,
                           available_corpus_input_tokens=available, unique_input_positions=step * batch_tokens,
                           corpus_epochs=step * batch_tokens / available, flops=None,
                           validation_seconds=validation_seconds, checkpoint_seconds=checkpoint_seconds)
            if temporal:
                row.update(G=cfg.grad_passes, learning_rates=lr, clipping_fraction=clipped / step,
                           tr=tr_stats, dev_seconds=validation_seconds, comparison_signature=comparison_signature,
                           variant_signature=packed_meta["variant_signature"])
            append_jsonl(out / "metrics.jsonl", row)
            if profiling and step > cfg.profile_warmup_steps:
                profile_rows.append(row)
        if not profiling and step in checkpoint_steps:
            save_checkpoint("equal_tokens" if step == total_steps else "common_step")
        elif packed and not profiling and step % cfg.resume_interval == 0:
            save_checkpoint()

    if step < total_steps and reason == "target_reached":
        reason = "requested_step_boundary"
    needs_partial_snapshot = packed and step > 0 and step < total_steps and step not in checkpoint_steps
    if not profiling and (step != saved_step or needs_partial_snapshot):
        save_checkpoint("time_cap" if step else None)
    elif not profiling and rank == 0 and step > 0 and step != total_steps:
        _store_snapshot(out, None, None, config, "time_cap", out / f"step_{step:06d}.pt")
    if rank == 0:
        elapsed = prior_elapsed + time.monotonic() - start_time
        status_name = "success" if step >= total_steps and not measuring else "partial"
        if measuring and step == cfg.profile_warmup_steps + cfg.measure_steps:
            status_name, reason = "profile_complete", "measured_steps_reached"
        status = {"status": status_name, "reason": reason,
                  "run_id": run_id, "comparison_signature": comparison_signature,
                  "optimizer_step": step, "input_tokens_seen": step * batch_tokens,
                  "target_input_tokens": total_steps * batch_tokens,
                  "elapsed_seconds": elapsed, "gpu_hours": elapsed * world / 3600 if device.type == "cuda" else 0,
                  "checkpoint": str(out / "resume.pt") if not profiling else None}
        if packed:
            status.update(budget=asdict(budget), parameters=model.parameter_report,
                          forward_token_evaluations=forward_tokens, supervised_target_tokens_seen=seen_targets,
                          next_sample_index=step * cfg.global_batch_sequences,
                          validation_seconds=validation_seconds, checkpoint_seconds=checkpoint_seconds, flops=None)
        if temporal:
            status.update(variant_signature=packed_meta["variant_signature"], initial_fingerprint=fingerprint,
                          dev_seconds=validation_seconds, clipping_fraction=clipped / step if step else None)
        write_json(out / "status.json", status)
        if profiling:
            for_k = {k: [r["step_seconds"] for r in profile_rows if r["K"] == k] for k in (1, 2, 3) + ((cfg.fixed_k,) if temporal else ())}
            times = [r["step_seconds"] for r in profile_rows]
            write_json(out / "profile.json", {
                "p50_seconds": float(np.percentile(times, 50)) if times else None,
                "p90_seconds": float(np.percentile(times, 90)) if times else None,
                **({"K": cfg.fixed_k, "G": cfg.grad_passes, "initial_fingerprint": fingerprint} if temporal else {}),
                "experiment": exp, "world_size": world, "micro_batch_sequences": cfg.micro_batch_sequences,
                "global_batch_sequences": cfg.global_batch_sequences, "seq_len": cfg.seq_len,
                "dtype": cfg.dtype, "k3_per_block": cfg.k3_per_block,
                "checkpoint_layers": config.model.checkpoint_layers, "loss_chunk_size": config.model.loss_chunk_size,
                "attention_backend": config.model.attention_backend, "far_backend": config.model.far_backend,
                "seed": cfg.seed, "manifest_sha256": manifest_hash, "revision": assets["revision"],
                "batch_tokens": batch_tokens, "available_tokens": len(corpus) * corpus.length,
                "step_seconds_by_k": {k: sum(v) / len(v) for k, v in for_k.items() if v},
                "samples_by_k": {k: len(v) for k, v in for_k.items()},
                "peak_allocated_bytes": max((row["peak_allocated_bytes"] or 0 for row in profile_rows), default=0),
                **({"peak_reserved_bytes": max((row["peak_reserved_bytes"] or 0 for row in profile_rows), default=0)}
                   if measuring else {}),
                "device": str(device), "runtime": runtime, "protocol": protocol, "status": status["status"],
                **(profile_estimate(cfg, budget, profile_rows, elapsed, setup_seconds, profile_warmup_seconds)
                   if measuring else {}),
            })
        return status
