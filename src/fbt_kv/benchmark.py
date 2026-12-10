"""Persistent storage, synchronized latency, and CUDA allocator metrics."""

import statistics
import time
from pathlib import Path

import torch

from .data import append_jsonl
from .evaluate import load_inference_model
from .train import memory, sync


@torch.inference_mode()
def benchmark(config):
    cold_start = time.perf_counter()
    model, meta, device = load_inference_model(config)
    sync(device)
    setup_seconds = time.perf_counter() - cold_start
    cfg = config.inference
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    capacity = cfg.bench_capacity
    prompt = capacity - cfg.bench_decode_steps
    if not 1 <= prompt <= capacity <= model.config.max_position_embeddings:
        raise ValueError("Benchmark prompt and decode must fit in the requested model context")
    if (cfg.mode not in {"exact", "parallel"} or cfg.bench_repeats < 1 or cfg.batch_size < 1
            or cfg.bench_warmups < 0 or cfg.bench_decode_steps < 1):
        raise ValueError("Benchmark mode is exact or parallel with positive repeats and batch")
    repeat = cfg.bench_repeats
    warmup = cfg.bench_warmups
    batch = cfg.batch_size
    k = model.effective_k(cfg.k)
    row = {**meta, "capacity": capacity, "prompt_length": prompt, "batch_size": batch,
           "K": None if cfg.mode == "exact" else k,
           "prefill": "exact" if cfg.mode == "exact" else "parallel_K",
           "dtype": cfg.dtype, "backend": model.attention.backend, "far_backend": model.attention.far_method,
           "warmups": warmup, "repeats": repeat, "decode_steps": cfg.bench_decode_steps,
           "model_setup_seconds": setup_seconds,
           "prefill_timing": "cuda_events" if device.type == "cuda" else "wall_clock",
           "ttft_definition": "GPU token IDs through prefill and first argmax; excludes tokenization and transfer",
           "model_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
           "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    measurements = []
    event_start = event_prefill = None
    if device.type == "cuda":
        event_start = torch.cuda.Event(enable_timing=True)
        event_prefill = torch.cuda.Event(enable_timing=True)
    try:
        g = torch.Generator(device="cpu").manual_seed(config.training.seed)
        ids = torch.randint(model.config.vocab_size, (batch, capacity), generator=g).to(device)
        for i in range(warmup + repeat):
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            baseline = memory(device)
            start = time.perf_counter()
            if event_start is not None:
                event_start.record()
            if cfg.mode == "exact":
                logits, state = model.prefill_exact(ids[:, :prompt], capacity)
            else:
                logits, state = model.prefill_parallel(ids[:, :prompt], k, capacity)
            if event_prefill is not None:
                event_prefill.record()
            latency = time.perf_counter() - start
            prefill_memory = memory(device)
            first_token = logits.argmax(dim=-1)
            sync(device)
            ttft = time.perf_counter() - start
            if event_prefill is not None:
                latency = event_start.elapsed_time(event_prefill) / 1000
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            decode_start = time.perf_counter()
            for t in range(prompt, capacity):
                logits, state = model.decode_step(ids[:, t:t + 1], state)
            sync(device)
            decode_seconds = time.perf_counter() - decode_start
            stats = state.stats()
            ebytes = state.layers[0].key.element_size()
            expected = 2 * batch * ebytes * model.config.num_key_value_heads * model.head_dim * (
                sum(layer.capacity for layer in state.layers)
            )
            if stats["allocated_kv_storage_bytes"] != expected or stats["logical_used_kv_bytes"] != expected:
                raise RuntimeError(f"Unexpected physical KV allocation: {stats}, expected {expected}")
            if i >= warmup:
                measurements.append({"prefill_seconds": latency, "ttft_seconds": ttft,
                                     "decode_seconds": decode_seconds, "baseline_memory": baseline,
                                     "prefill_memory": prefill_memory, "decode_memory": memory(device)})
            del state, logits, first_token
        row.update(stats, status="success", occupied_length=capacity, expected_kv_bytes=expected,
                   prefill_seconds=statistics.median(m["prefill_seconds"] for m in measurements),
                   ttft_seconds=statistics.median(m["ttft_seconds"] for m in measurements),
                   decode_seconds=statistics.median(m["decode_seconds"] for m in measurements),
                   measurements=measurements)
        row["decode_tokens_per_second"] = (
            batch * cfg.bench_decode_steps / row["decode_seconds"] if cfg.bench_decode_steps else None
        )
    except torch.cuda.OutOfMemoryError as exc:
        row.update(status="oom", reason=str(exc))
    append_jsonl(out / "benchmark_results.jsonl", row)
    return row
