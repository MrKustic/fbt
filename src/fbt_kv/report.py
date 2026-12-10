"""Generate comparisons only over aligned saved checkpoints and held-out examples."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from .pretrained import PARAMETERS

EXPERIMENTS = tuple(PARAMETERS)
COMPATIBILITY = ("seed", "input_tokens_seen", "revision", "eval_manifest_sha256", "split", "suite",
                 "length", "backend", "far_backend", "dtype", "train_manifest_sha256", "comparison_signature")


def _rows(root, filename):
    for path in sorted(root.rglob(filename)):
        with path.open() as stream:
            for line in stream:
                if line.endswith("\n") and line.strip():
                    yield json.loads(line)


def _csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if columns:
            writer.writeheader()
            writer.writerows(rows)


def _compatible(row):
    return tuple(row.get(field) for field in COMPATIBILITY)


def _checkpoint_id(row):
    return row.get("checkpoint_id") or (str(Path(row.get("checkpoint_path", "")).parent), row.get("step"))


def _by_sample(rows):
    if len({_checkpoint_id(row) for row in rows}) > 1:
        return {}
    return {row["sample_id"]: row for row in rows}


def _nll(rows):
    return sum(row["nll_sum"] for row in rows) / sum(row["n_targets"] for row in rows)


def _position_rows(examples):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in examples:
        key = (row["experiment"], row["mode"], row["K"], row["source"], row["prompt_length"],
               row.get("continuation_tokens"), _checkpoint_id(row), _compatible(row))
        for position, (nll, n) in row["position_bins"].items():
            if n:
                groups[key][position][row["sample_id"]] = (nll, n)
    for (exp, mode, k, source, prompt, continuation, checkpoint, metadata), bins in groups.items():
        for position, samples in sorted(bins.items(), key=lambda row: int(row[0])):
            count = sum(value[1] for value in samples.values())
            nll = sum(value[0] for value in samples.values())
            yield {"experiment": exp, "mode": mode, "K": k, "source": source, "prompt_length": prompt,
                   "continuation_tokens": continuation, "checkpoint_id": checkpoint,
                   **dict(zip(COMPATIBILITY, metadata)), "position_start": position, "n_examples": len(samples),
                   "n_targets": count, "nll_sum": nll, "nll": nll / count}


def _pilot_rows(examples):
    groups = defaultdict(lambda: defaultdict(list))
    for row in examples:
        if row["mode"] == "exact" and row["split"] == "test" and row["length"] == 2048:
            if row["checkpoint"] == "time_cap":
                continue
            groups[_compatible(row)][row["experiment"]].append(row)
    result = {}
    for key, group in groups.items():
        by_exp = {exp: _by_sample(group[exp]) for exp in EXPERIMENTS}
        common = set.intersection(*(set(rows) for rows in by_exp.values()))
        suite = key[COMPATIBILITY.index("suite")]
        if not common:
            continue
        signature = (key[1], len(common))
        if suite in result and signature <= result[suite][0]:
            continue
        result[suite] = (signature, key, {
            exp: [rows[i] for i in sorted(common)] for exp, rows in by_exp.items()
        })
    return result


def _nominal(exp, tokens):
    global_count = 32 if exp == "E0" else 4
    return 2 * 2 * 5 * 64 * (global_count * tokens + (32 - global_count) * min(tokens, 256)) / 2**20


def _fmt(value):
    if value is None:
        return "NA"
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def make_report(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    examples = list(_rows(root, "eval_examples.jsonl"))
    eval_rows = list(_rows(root, "eval_results.jsonl"))
    bench = list(_rows(root, "benchmark_results.jsonl"))
    train = [row for exp in EXPERIMENTS for row in _rows(root / exp, "metrics.jsonl")]
    aligned = _pilot_rows(examples)
    natural_group = aligned.get("natural")
    synthetic_group = aligned.get("synthetic")
    if natural_group and synthetic_group and (
        natural_group[1][:4] != synthetic_group[1][:4] or natural_group[1][7:] != synthetic_group[1][7:]
        or any(_checkpoint_id(natural_group[2][exp][0]) != _checkpoint_id(synthetic_group[2][exp][0])
               for exp in EXPERIMENTS)
    ):
        synthetic_group = None
    primary = []
    for exp in EXPERIMENTS:
        natural = [] if not natural_group else natural_group[2][exp]
        synthetic = [] if not synthetic_group else synthetic_group[2][exp]
        ref = natural[0] if natural else synthetic[0] if synthetic else {}
        measured = [
            row for row in bench if row["experiment"] == exp and row["batch_size"] == 1
            and row["capacity"] == 2048 and row["status"] == "success"
            and ref and row["input_tokens_seen"] == ref["input_tokens_seen"]
            and all(row.get(field) == ref.get(field) for field in ("seed", "revision", "dtype", "backend", "far_backend"))
            and _checkpoint_id(row) == _checkpoint_id(ref)
            and row["prefill"] == "parallel_K" and row["K"] == 1
        ]
        latest_benchmark = measured[-1] if measured else {}
        loss = _nll(natural) if natural else None
        status_file = root / exp / "status.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        primary.append({"experiment": exp, "parameters": ref.get("parameter_count", PARAMETERS[exp]),
                        "N_star": ref.get("target_input_tokens", status.get("target_input_tokens")),
                        "trained_input_tokens": status.get("input_tokens_seen"),
                        "compared_input_tokens": ref.get("input_tokens_seen"),
                        "elapsed_seconds": ref.get("elapsed_seconds", status.get("elapsed_seconds")),
                        "gpu_hours": ref.get("gpu_hours", status.get("gpu_hours")),
                        "exact_natural_2k_n": len(natural) if natural else None,
                        "exact_natural_2k_nll": loss, "exact_natural_2k_ppl": math.exp(loss) if loss is not None else None,
                        "exact_retrieval_n": len(synthetic) if synthetic else None,
                        "exact_retrieval_answer_accuracy": (sum(row["sequence_correct"] for row in synthetic) /
                                                           len(synthetic) if synthetic else None),
                        "nominal_kv_mib_2k": _nominal(exp, 2048), "nominal_kv_mib_8k": _nominal(exp, 8192),
                        "measured_decode_tokens_per_second_b1_2k_k1_prefill": latest_benchmark.get("decode_tokens_per_second"),
                        "training_status": status.get("status")})
    mismatch = []
    parallel = defaultdict(dict)
    exact = defaultdict(dict)
    for row in examples:
        if row["experiment"] not in {"E2", "E3", "E4"} or row["suite"] != "natural":
            continue
        if row["checkpoint"] == "time_cap":
            continue
        signature = (row["experiment"], _compatible(row), _checkpoint_id(row))
        if row["mode"] == "exact":
            exact[signature][row["sample_id"]] = row
        elif row["mode"] == "parallel_K":
            parallel[(signature, row["K"])][row["sample_id"]] = row
    for (signature, k), other in parallel.items():
        common = sorted(other.keys() & exact[signature].keys())
        if common:
            e_nll = _nll([exact[signature][i] for i in common])
            p_nll = _nll([other[i] for i in common])
            mismatch.append({"experiment": signature[0], **dict(zip(COMPATIBILITY, signature[1])),
                             "K": k, "checkpoint_id": signature[2], "n_examples": len(common), "exact_nll": e_nll,
                             "parallel_nll": p_nll, "delta_exact_minus_parallel": e_nll - p_nll})
    contrasts = []
    paired = []
    if natural_group:
        by_exp = natural_group[2]
        for label, x, y in (("far_minus_full", "E3", "E2"), ("hybrid_penalty", "E1", "E0"),
                            ("recovery_far", "E1", "E3"), ("full_minus_hybrid", "E2", "E1")):
            contrasts.append({"contrast": label, "a": x, "b": y, "n_examples": len(by_exp[x]),
                              "nll_a_minus_b": _nll(by_exp[x]) - _nll(by_exp[y])})
            for a, b in zip(by_exp[x], by_exp[y]):
                paired.append({"contrast": label, "sample_id": a["sample_id"], "doc_id": a["doc_id"],
                               "nll_a_minus_b": a["nll_sum"] / a["n_targets"] - b["nll_sum"] / b["n_targets"]})
    _csv(output / "primary.csv", primary)
    _csv(output / "contrasts.csv", contrasts)
    _csv(output / "paired_examples.csv", paired)
    _csv(output / "exact_vs_parallel.csv", mismatch)
    _csv(output / "eval_all.csv", eval_rows)
    _csv(output / "eval_position_bins.csv", list(_position_rows(examples)))
    _csv(output / "time_cap_eval.csv", [row for row in eval_rows if row["checkpoint"] == "time_cap"])
    _csv(output / "benchmarks.csv", bench)
    _csv(output / "training.csv", train)

    fields = ("experiment", "parameters", "compared_input_tokens", "gpu_hours", "exact_natural_2k_n",
              "exact_natural_2k_nll", "exact_natural_2k_ppl", "exact_retrieval_n", "exact_retrieval_answer_accuracy",
              "nominal_kv_mib_2k", "nominal_kv_mib_8k", "training_status")
    lines = ["# E0–E4 pilot", "", "| " + " | ".join(fields) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(_fmt(row[key]) for key in fields) + " |" for row in primary)
    lines += ["", "KV values in this table are analytical for BF16 and B=1. Allocator and storage measurements are in benchmarks.csv.",
              "The quality table uses the largest compatible checkpoint and the shared sample intersection across E0–E4.",
              "Synthetic accuracy requires every answer token under teacher forcing. Greedy scores appear separately in eval_all.csv.",
              "E4 uses DDP in the pilot. Training uses one differentiable pass. One training seed cannot establish between-seed uncertainty.",
              "Pretraining overlap with the held-out corpus is possible. E2/E3 add trainable parameters relative to E1.", ""]
    if contrasts:
        lines.extend(f"- {row['contrast']} = {row['nll_a_minus_b']:.6g} nats/token "
                     f"on {row['n_examples']} shared examples." for row in contrasts)
    (output / "README.md").write_text("\n".join(lines) + "\n")
    _plots(output, train, primary, mismatch, synthetic_group, bench)


def _plots(out, train, primary, mismatch, synthetic_group, bench):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot(name, rows, x, y, group, xlabel, ylabel, scatter=False):
        if not rows:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5))
        by_series = defaultdict(list)
        for row in rows:
            if row.get(x) is not None and row.get(y) is not None:
                by_series[row[group]].append((row[x], row[y]))
        if not by_series:
            plt.close(fig)
            return
        for label, values in sorted(by_series.items()):
            # Sort by x while preserving multiple benchmark repeats at the same x.
            xs, ys = zip(*sorted(values))
            if scatter:
                ax.scatter(xs, ys, label=label)
            else:
                ax.plot(xs, ys, ".-", label=label)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)

    plot("learning_by_tokens", train, "input_tokens_seen", "loss", "experiment", "Input tokens", "Training CE")
    plot("learning_by_gpu_hours", [r for r in train if r["gpu_hours"] > 0],
         "gpu_hours", "loss", "experiment", "GPU-hours", "Training CE")
    plot("quality_by_kv", primary, "nominal_kv_mib_2k", "exact_natural_2k_nll", "experiment",
         "Nominal BF16 KV MiB (B=1, 2K)", "Exact natural NLL", scatter=True)
    plot("exact_vs_parallel", [r for r in mismatch if r["length"] == 2048],
         "K", "delta_exact_minus_parallel", "experiment", "Parallel passes", "Exact − parallel NLL")
    if synthetic_group:
        cases = []
        for exp, rows in synthetic_group[2].items():
            groups = defaultdict(list)
            for row in rows:
                groups[(row["task"], row["distance"])].append(row)
            for (task, dist), values in groups.items():
                n = len(values)
                correct = sum(row["sequence_correct"] for row in values)
                accuracy = correct / n
                z = 1.959963984540054
                denominator = 1 + z * z / n
                midpoint = (accuracy + z * z / (2 * n)) / denominator
                radius = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / denominator
                cases.append({"experiment": exp, "task": task, "distance": dist, "n": n,
                              "correct": correct, "accuracy": accuracy,
                              "wilson_95_low": max(0.0, midpoint - radius),
                              "wilson_95_high": min(1.0, midpoint + radius)})
        _csv(out / "retrieval_distance.csv", cases)
        for task in sorted({r["task"] for r in cases}):
            plot(f"retrieval_{task}", [r for r in cases if r["task"] == task],
                 "distance", "accuracy", "experiment", "Record–query token distance", "Answer accuracy")
    measured = [r for r in bench if r["status"] == "success"]
    for row in measured:
        row["prefill_peak"] = max((i["prefill_memory"]["peak_allocated_bytes"] or 0
                                   for i in row["measurements"]), default=0) or None
        row["series"] = (f'{row["experiment"]} B={row["batch_size"]} {row["prefill"]} K={row["K"]} '
                         f'{row["dtype"]} {row["backend"]} N={row["input_tokens_seen"]}')
    plot("prefill_latency", measured, "prompt_length", "prefill_seconds", "series", "Prompt tokens", "Prefill seconds")
    plot("prefill_peak_vram", measured, "prompt_length", "prefill_peak", "series", "Prompt tokens", "Peak allocated bytes")
    plot("decode_throughput", measured, "capacity", "decode_tokens_per_second", "series", "Capacity", "Decode tokens/second")
