"""Exact teacher-forced replay and explicitly labeled K-pass evaluation."""

import fcntl
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .config import is_temporal, uses_packed_corpus, validate_experiment
from .data import Corpus, append_jsonl, write_json
from .model import token_nll
from .pretrained import asset_manifest, build_model, digest
from .train import device_for, sync


def load_inference_model(config):
    device = device_for(config)
    checkpoint = config.inference.checkpoint
    if checkpoint:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        architecture = OmegaConf.create(payload["config"])
        packed = uses_packed_corpus(architecture)
        if is_temporal(architecture) != is_temporal(config):
            raise ValueError("Use the profile stored in the checkpoint")
        if packed:
            if is_temporal(architecture):
                from .temporal_assets import verify_temporal as verify_assets
                if architecture.experiment.id != config.experiment.id or payload["meta"]["experiment"] != config.experiment.id:
                    raise ValueError("Temporal checkpoint variant mismatch")
            else:
                from .scratch_assets import verify_assets

            if uses_packed_corpus(config):
                architecture.assets.path = config.assets.path
            manifest = verify_assets(architecture.assets)
            saved_assets = payload["meta"]["identity"]["assets"]
            if manifest != saved_assets:
                raise ValueError("Checkpoint assets, architecture or tokenizer fingerprint differ")
            validate_experiment(architecture)
        else:
            architecture.model.local_model_path = config.model.local_model_path
        if config.inference.override_backend:
            architecture.model.attention_backend = config.model.attention_backend
            architecture.model.far_backend = config.model.far_backend
        if not packed and not architecture.model.tiny:
            manifest = asset_manifest(architecture.model.local_model_path)
            if manifest["revision"] != payload["meta"]["revision"]:
                raise ValueError("Evaluation requires the same pretrained snapshot used for training")
        model = build_model(architecture, payload["weights"], scratch_identity=saved_assets if packed else None,
                            initial_gain=payload["meta"].get("initial_gain"))
        meta = {**payload["meta"], "checkpoint": Path(checkpoint).stem,
                "checkpoint_path": str(checkpoint)}
        tokenizer_path = architecture.assets.path if packed else architecture.model.local_model_path
    else:
        packed = uses_packed_corpus(config)
        if packed:
            from .scratch_assets import initialization, verify_assets
            if is_temporal(config):
                from .temporal_assets import verify_temporal as verify_assets

            manifest = verify_assets(config.assets)
        model = build_model(config, scratch_identity=manifest if packed else None)
        meta = {"experiment": config.experiment.id, "checkpoint": "base", "step": 0,
                "input_tokens_seen": 0, "seed": config.training.seed,
                "parameter_count": sum(p.numel() for p in model.parameters())}
        if packed:
            meta.update(profile=config.profile, revision=manifest["revision"], parameters=model.parameter_report,
                        identity={"assets": manifest, "initialization": ("Base" if is_temporal(config) else initialization(manifest, config.training.seed))})
        else:
            meta["revision"] = "tiny-random" if config.model.tiny else asset_manifest(config.model.local_model_path)["revision"]
        tokenizer_path = config.assets.path if packed else config.model.local_model_path
    dtype = torch.bfloat16 if config.inference.dtype == "bf16" else torch.float32
    model.to(device=device, dtype=dtype).eval().assert_tied()
    if is_temporal(config):
        intervention = config.inference.intervention
        if intervention == "delta_off" and meta["experiment"] not in {"T4", "T6"}:
            raise ValueError("delta_off requires T4 or T6")
        if intervention == "carry_off" and meta["experiment"] == "T0":
            raise ValueError("T0 has no carry")
        model.intervention = intervention
        meta["intervention"] = intervention
    model.tokenizer_path = tokenizer_path
    return model, meta, device


@torch.inference_mode()
def score_batch(model, inputs, labels, score_start, score_end, mode, k, prompt_length):
    nll = torch.zeros_like(labels, dtype=torch.float32)
    correct = torch.zeros_like(labels, dtype=torch.bool)
    if mode == "parallel":
        hidden = model.parallel_forward(inputs, K=k, collect_logits=False).hidden
        for start in range(score_start, score_end, model.loss_chunk_size):
            end = min(start + model.loss_chunk_size, score_end)
            logits = model.logits(hidden[:, start:end])
            nll[:, start:end] = token_nll(logits, labels[:, start:end])
            correct[:, start:end] = logits.argmax(dim=-1).eq(labels[:, start:end])
    else:
        if mode == "approx":
            if not 1 <= prompt_length <= score_end:
                raise ValueError("Approximate prefill needs a prefix shorter than the scored sequence")
            logits, state = model.prefill_parallel(inputs[:, :prompt_length], k, inputs.size(1))
            start = prompt_length - 1
        elif mode == "exact":
            start = 0
            kind = inputs.device.type
            cache_dtype = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else None
            state = model.init_decode_state(inputs.size(0), inputs.size(1), dtype=cache_dtype)
        else:
            raise ValueError("Evaluation mode must be exact, parallel, approx or grid")
        for t in range(start, score_end):
            wanted = score_start <= t
            if mode != "approx" or t != start:
                logits, state = model.decode_step(inputs[:, t:t + 1], state, return_logits=wanted)
            if wanted:
                nll[:, t] = token_nll(logits, labels[:, t])
                correct[:, t] = logits.argmax(dim=-1).eq(labels[:, t])
    return nll, correct


@torch.inference_mode()
def greedy_ids(model, prompt, steps, mode="exact", k=1):
    if steps < 1 or mode not in {"exact", "parallel"}:
        raise ValueError("Generation requires positive steps and exact or parallel prefill")
    capacity = prompt.size(1) + steps - 1
    if mode == "exact":
        logits, state = model.prefill_exact(prompt, capacity)
    else:
        logits, state = model.prefill_parallel(prompt, k, capacity)
    generated = []
    for i in range(steps):
        token = logits.argmax(dim=-1, keepdim=True)
        generated.append(token)
        if i + 1 < steps:
            logits, state = model.decode_step(token, state)
    return torch.cat(generated, dim=1)


def _greedy_score(model, input_ids, meta, max_count):
    # Fixed length per example includes the answer delimiter in the expected IDs.
    groups = defaultdict(list)
    for i, row in enumerate(meta[:max_count]):
        groups[(row["answer_start"], row["answer_end"])].append(i)
    results = {}
    for (start, end), ids in groups.items():
        expected = torch.tensor([meta[i]["answer_ids"] for i in ids], device=input_ids.device)
        generated = greedy_ids(model, input_ids[ids, :start], end - start)
        results.update(zip(ids, generated.eq(expected).all(dim=1).tolist()))
    return results


def _aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source"], row.get("task"), row.get("distance"))].append(row)
        if row["source"] != "synthetic":
            groups[("pooled_natural", None, None)].append(row)
    for (source, task, distance), group in groups.items():
        count = sum(row["n_targets"] for row in group)
        nll = sum(row["nll_sum"] for row in group)
        correct = sum(row["sequence_correct"] for row in group)
        greedy = [row["greedy_correct"] for row in group if row["greedy_correct"] is not None]
        yield {"source": source, "task": task, "distance": distance, "n_examples": len(group),
               "n_targets": count, "nll_sum": nll, "nll": nll / count,
               "ppl": math.exp(nll / count), "correct_sequences": correct, "sequence_accuracy": correct / len(group),
               "correct_tokens": sum(row["tokens_correct"] for row in group),
               "greedy_n": len(greedy), "greedy_correct": sum(greedy),
               "greedy_accuracy": sum(greedy) / len(greedy) if greedy else None}


def _read_records(path):
    if not path.exists():
        return []
    rows = []
    with path.open("r+b") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                # The last write may have been interrupted by the Slurm deadline.
                stream.truncate(stream.tell() - len(line))
                break
            rows.append(json.loads(line))
    return rows


def _selection_matches(row, context):
    return all(row.get(key) == value for key, value in context.items())


def evaluate(config):
    output = Path(config.out)
    output.mkdir(parents=True, exist_ok=True)
    status = output / "eval_status.json"
    with (output / ".eval.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Evaluation already owns {output}") from exc
        write_json(status, {"status": "running", "mode": config.inference.mode, "completed_examples": 0})
        try:
            _evaluate(config, output, status)
        except Exception as exc:
            previous = json.loads(status.read_text())
            write_json(status, {**previous, "status": "error", "reason": str(exc)})
            raise


def _evaluate(config, output, status):
    model, meta, device = load_inference_model(config)
    cfg = config.inference
    if meta.get("profile") in {"scratch135", "temporal135"}:
        from .packed import PackedCorpus, check_identity

        if cfg.suite == "natural":
            corpus = PackedCorpus(config.data.prepared_dir, cfg.split, cfg.length, verify=True)
            check_identity(corpus.manifest, meta["identity"]["assets"])
            if is_temporal(config):
                if (corpus.manifest["seed"] != config.data.seed or
                        corpus.manifest["fineweb_revision"] != config.data.fineweb_revision or
                        corpus.manifest["vocab_size"] != model.config.vocab_size or
                        corpus.manifest["eos_token_id"] != model.config.eos_token_id):
                    raise ValueError("Temporal evaluation corpus settings differ")
                if "train_manifest_sha256" in meta and digest(corpus.manifest_path) != meta["train_manifest_sha256"]:
                    raise ValueError("Temporal evaluation corpus differs from the training snapshot")
        else:
            from .diagnostics import open_diagnostic

            corpus = open_diagnostic(config, meta["identity"]["assets"])
    else:
        corpus = Corpus(config.data.prepared_dir, cfg.split, cfg.suite, cfg.length)
    if not model.config.max_position_embeddings >= cfg.length:
        raise ValueError("Evaluation length exceeds model context")
    if not getattr(corpus, "verified_bpe", False) and meta["revision"] not in (corpus.tokenizer_revision, "tiny-random"):
        raise ValueError("Evaluation tokenizer revision differs from model assets")
    modes = [("parallel", k) for k in cfg.eval_ks] if cfg.mode == "grid" else [(cfg.mode, cfg.k)]
    if cfg.mode == "grid" and model.mode == "none":
        modes = [("parallel", 1)]
    limit = min(cfg.limit, len(corpus))
    if not 0 <= cfg.offset < limit or min(cfg.batch_size, cfg.position_bin_size) < 1:
        raise ValueError("Evaluation selection, batch and position bins must be nonempty")
    continuation_end = None
    if cfg.mode == "approx":
        available = cfg.length - cfg.prompt_length + (cfg.suite == "synthetic")
        count = available if cfg.continuation_tokens is None else cfg.continuation_tokens
        if not 1 <= cfg.prompt_length < cfg.length or not 1 <= count <= available:
            raise ValueError("Approximate prefill needs a positive continuation inside the context")
        continuation_end = cfg.prompt_length - 1 + count
    examples_path = output / "eval_examples.jsonl"
    summary_path = output / "eval_results.jsonl"
    examples = _read_records(examples_path)
    summaries = _read_records(summary_path)
    for mode, requested_k in modes:
        k = None if mode == "exact" else model.effective_k(requested_k)
        method = {"exact": "exact", "parallel": "parallel_K", "approx": "approx_prefill_K_then_replay"}[mode]
        context = {
            **meta, "eval_manifest_sha256": digest(corpus.manifest_path),
            "split": cfg.split, "suite": cfg.suite, "length": cfg.length, "mode": method, "K": k,
            "prompt_length": cfg.prompt_length if mode == "approx" else None,
            "continuation_tokens": continuation_end - cfg.prompt_length + 1 if mode == "approx" else None,
            "backend": model.attention.backend, "far_backend": model.attention.far_method,
            "dtype": cfg.dtype, "requested_examples": limit - cfg.offset,
            "selection_start": cfg.offset, "selection_stop": limit,
            "position_bin_size": cfg.position_bin_size,
            "greedy_limit": cfg.greedy_limit if cfg.suite == "synthetic" and mode == "exact" else None,
        }
        sync(device)
        tick = time.monotonic()
        restored = {row["sample_id"]: row for row in examples if _selection_matches(row, context)}
        selection = range(cfg.offset, limit)
        selected_ids = [corpus.metadata[i]["sample_id"] for i in selection]
        results = [restored[sample] for sample in selected_ids if sample in restored]
        remaining = [i for i in selection if corpus.metadata[i]["sample_id"] not in restored]
        for offset in range(0, len(remaining), cfg.batch_size):
            indices = remaining[offset:offset + cfg.batch_size]
            ids, labels, mask, rows = corpus.batch(indices, device)
            start, end = 0, cfg.length
            if cfg.suite == "synthetic":
                start = min(row["answer_start"] - 1 for row in rows)
                end = max(row["answer_end"] - 1 for row in rows)
            if mode == "approx":
                if cfg.suite == "synthetic" and (cfg.prompt_length - 1 > start or continuation_end < end):
                    raise ValueError("Synthetic continuation must include the complete answer and delimiter")
                start = max(start, cfg.prompt_length - 1)
                end = min(end, continuation_end)
                mask[:, :start] = False
                mask[:, end:] = False
            if start >= end:
                raise ValueError("Evaluation prefix leaves no scoreable targets")
            nll, correct = score_batch(model, ids, labels, start, end, mode, k or 1, cfg.prompt_length)
            per_seq = torch.stack(((nll * mask).sum(dim=1), mask.sum(dim=1),
                                   (correct & mask).sum(dim=1)), dim=-1).tolist()
            greedy = {}
            if cfg.suite == "synthetic" and mode == "exact" and indices[0] < cfg.greedy_limit:
                greedy = _greedy_score(model, ids, rows, sum(i < cfg.greedy_limit for i in indices))
            bins = {}
            if cfg.suite == "natural":
                for pos in range(0, cfg.length, cfg.position_bin_size):
                    region = slice(pos, pos + cfg.position_bin_size)
                    stats = torch.stack(((nll[:, region] * mask[:, region]).sum(dim=1),
                                         mask[:, region].sum(dim=1)), dim=-1)
                    bins[str(pos)] = stats.tolist()
            for i, (row, stats) in enumerate(zip(rows, per_seq)):
                total, count, hits = stats
                if count <= 0:
                    raise ValueError("Evaluation example has no supervised targets after prefix")
                result = {
                    **context, "sample_id": row["sample_id"], "doc_id": row.get("doc_id"),
                    "source": row["source"], "task": row.get("task"), "distance": row.get("distance"),
                    "nll_sum": total, "n_targets": int(count), "tokens_correct": int(hits),
                    "sequence_correct": hits == count, "greedy_correct": greedy.get(i),
                    "position_bins": {pos: values[i] for pos, values in bins.items()},
                }
                results.append(result)
                append_jsonl(examples_path, result)
            write_json(status, {"status": "running", "mode": method, "K": k,
                                "completed_examples": len(results), "requested_examples": limit - cfg.offset})
        sync(device)
        elapsed = time.monotonic() - tick
        summarized = {(row["source"], row["task"], row["distance"])
                      for row in summaries if _selection_matches(row, context)}
        for row in _aggregate(results):
            if (row["source"], row["task"], row["distance"]) not in summarized:
                append_jsonl(summary_path, {**context, **row, "elapsed_seconds": elapsed,
                                            "resumed_examples": len(selected_ids) - len(remaining),
                                            "status": "success"})
    write_json(status, {"status": "success", "mode": cfg.mode, "completed_examples": limit - cfg.offset,
                        "requested_examples": limit - cfg.offset, "modes_completed": len(modes)})
