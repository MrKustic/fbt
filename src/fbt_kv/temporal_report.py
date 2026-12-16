"""Token-weighted paired comparisons on aligned windows, with block resampling."""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .report import _csv, _rows

CONTRASTS = {
    "T1-T0": {"T1": 1, "T0": -1},
    "T2-T1": {"T2": 1, "T1": -1},
    "T4-T1": {"T4": 1, "T1": -1},
    "T6-T2": {"T6": 1, "T2": -1},
    "T6-T4": {"T6": 1, "T4": -1},
    "(T6-T2)-(T4-T1)": {"T6": 1, "T2": -1, "T4": -1, "T1": 1},
}


def paired(samples, coefficients, *, bootstrap=False):
    keys = sorted(set.intersection(*(set(samples[name]) for name in coefficients)))
    if not keys:
        raise ValueError("No matching sample IDs")
    counts = np.asarray([samples[next(iter(coefficients))][k][1] for k in keys])
    delta = np.zeros(len(keys), dtype=np.float64)
    for name, coefficient in coefficients.items():
        values = [samples[name][key] for key in keys]
        if not np.array_equal(counts, [value[1] for value in values]):
            raise ValueError("Misaligned target counts")
        delta += coefficient * np.array([value[0] for value in values])
    result = {"n": len(keys), "delta_nll": delta.sum() / counts.sum(), "ci_low": None, "ci_high": None}
    if bootstrap and len(keys) >= 16 and len(keys) % 8 == 0:
        blocks = len(keys) // 8
        rng = np.random.default_rng(42)
        indices = rng.integers(blocks, size=(2000, blocks))
        draws = delta.reshape(-1, 8).sum(1)[indices].sum(1) / counts.reshape(-1, 8).sum(1)[indices].sum(1)
        result["ci_low"], result["ci_high"] = np.quantile(draws, [.025, .975])
    return result


def _method(row):
    intervention = row.get("intervention", "none")
    if row["mode"] == "exact":
        return "exact"
    if row["mode"] != "parallel_K":
        return None
    if intervention != "none":
        return f"{intervention}_K{row['K']}"
    return f"parallel_K{row['K']}"


def report(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats, metrics, samples = {}, [], defaultdict(dict)
    plan_path = root / "series_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    test_size = 768 if plan else None
    signatures = set()
    for path in sorted((root / "runs").glob("T*/seed*/status.json")):
        status = json.loads(path.read_text())
        if status["status"] != "success":
            continue
        variant = path.parent.parent.name
        if variant in stats:
            raise ValueError(f"Multiple seeds for {variant}, use one series root per seed")
        logs = list(_rows(path.parent, "metrics.jsonl"))
        if not logs or logs[0]["optimizer_step"] != 0:
            raise ValueError(f"Missing step 0 for {variant}")
        signatures.add((status["comparison_signature"], status["initial_fingerprint"], status["input_tokens_seen"]))
        baseline = next(iter(logs[0]["dev"].values()))["nll"]
        stats[variant] = {"run_id": status["run_id"], "variant_signature": status["variant_signature"],
                          "parameters": status["parameters"]["unique"], "input_tokens": status["input_tokens_seen"],
                          "elapsed_s": status["elapsed_seconds"], "gpu_hours": status["gpu_hours"],
                          "update_tokens_s": sum(r["budget"]["batch_tokens"] for r in logs[1:]) /
                          sum(r["step_seconds"] for r in logs[1:]),
                          "peak_bytes": max((r["peak_allocated_bytes"] for r in logs[1:] if r["peak_allocated_bytes"]),
                                            default=None)}
        quick = next(iter(logs[0]["dev"].values()))
        metrics.append({"variant": variant, "split": "dev", "method": "step0_" + next(iter(logs[0]["dev"])),
                        "n": quick["windows"], "nll": baseline, "ppl": math.exp(baseline)})
        for row in _rows(root / "eval" / variant / path.parent.name, "eval_examples.jsonl"):
            if row["suite"] != "natural":
                continue
            if (row["run_id"] != status["run_id"] or row["experiment"] != variant
                    or row["variant_signature"] != status["variant_signature"]
                    or row["input_tokens_seen"] != status["input_tokens_seen"]):
                raise ValueError("Evaluation is from a different run, protocol or step")
            method = _method(row)
            if method is None:
                continue
            key = (row["split"], method, variant)
            sample_id = row["sample_id"]
            pair = (row["nll_sum"], row["n_targets"])
            if samples[key].setdefault(sample_id, pair) != pair:
                raise ValueError(f"Different scores for {key} {sample_id}")
        for (split, method, name), windows in list(samples.items()):
            if name != variant:
                continue
            total, count = np.asarray(list(windows.values())).sum(0)
            nll = total / count
            result = {"variant": name, "split": split, "method": method, "n": len(windows), "nll": nll,
                      "ppl": math.exp(nll), **stats[name]}
            if split == "dev" and method == next(iter(logs[0]["dev"])) and logs[-1].get("dev"):
                final = logs[-1]["dev"][method]
                if "quick_nll" in final:
                    result["quick_dev_shift_from_step0"] = final["quick_nll"] - baseline
            if split == "test" and test_size and method == ("parallel_K1" if name == "T0" else "parallel_K8"):
                result["complete"] = len(windows) == test_size
            metrics.append(result)
    if len(signatures) > 1:
        raise ValueError("Incompatible training protocols, budgets or initial weights")
    deltas = []
    warnings = []
    for split, method in (("test", "parallel_K8"), ("test", "exact"), ("dev", "parallel_K2"),
                          ("dev", "parallel_K4"), ("dev", "parallel_K8")):
        group = {}
        for variant in stats:
            actual = "parallel_K1" if variant == "T0" and method.startswith("parallel") else method
            if (split, actual, variant) in samples:
                group[variant] = samples[split, actual, variant]
        for label, coeff in CONTRASTS.items():
            if not coeff.keys() <= group.keys():
                continue
            row = paired(group, coeff, bootstrap=split == "test" and method == "parallel_K8"
                         and all(len(group[v]) == 768 for v in coeff))
            if split == "test" and test_size:
                row["complete"] = row["n"] >= (8 if method == "exact" else test_size)
            deltas.append({"split": split, "method": method, "contrast": label, **row})
            if split == "test" and method == "exact":
                aligned = {v: {k: val for k, val in samples["test", "parallel_K1" if v == "T0" else "parallel_K8", v].items()
                               if k in group[v]} for v in coeff}
                if all(aligned.values()) and all(set(group[v]) == set(aligned[v]) for v in coeff):
                    approx = paired(aligned, coeff)
                    if approx["n"] == row["n"] and (approx["delta_nll"] * row["delta_nll"] <= 0 or
                            abs(approx["delta_nll"] - row["delta_nll"]) >= abs(approx["delta_nll"]) * .5):
                        warnings.append(f"{label}: расхождение exact и parallel сопоставимо с эффектом. "
                                        "Нужна расширенная exact-выборка.")
    for v in stats:
        for split in ("test", "dev"):
            exact = samples.get((split, "exact", v))
            if not exact:
                continue
            for k in (1, 2, 4, 8):
                approx = samples.get((split, f"parallel_K{k}", v))
                if approx:
                    deltas.append({"split": split, "method": f"exact_minus_parallel_K{k}", "contrast": v,
                                   **paired({"exact": exact, "approx": approx}, {"exact": 1, "approx": -1})})
    _csv(out / "comparison.csv", metrics)
    _csv(out / "paired_deltas.csv", deltas)
    lines = ["# Temporal Residual", "", "Основные парные проверки на test", ""]
    for label in ("T4-T1", "T6-T2"):
        for method in ("parallel_K8", "exact"):
            row = next((r for r in deltas if r["split"] == "test" and r["method"] == method
                        and r["contrast"] == label), None)
            if row and row.get("complete", True):
                interval = "" if row["ci_low"] is None else f", 95% CI [{row['ci_low']:.6f}, {row['ci_high']:.6f}]"
                lines.append(f"- {label}, {method}, n={row['n']}, ΔNLL={row['delta_nll']:.6f}{interval}")
            else:
                lines.append(f"- {label}, {method} — pending")
    if plan:
        lines += ["", "## План серии", "", f"На вариант запрошено {plan['budget']['requested']:,} токенов, "
                  f"после округления {plan['budget']['effective']:,} за {plan['budget']['steps']} обновлений."]
        forecast = plan["forecasts"].get(str(plan["budget"]["requested"]))
        if forecast:
            lines += ["", "Прогноз по профилю, чистые часы обучения", ""]
            for variant, seconds in forecast["train_seconds"].items():
                lines.append(f"- {variant.upper()} — {seconds / 3600:.2f} ч")
            lines.append(f"- Серия с резервами — {forecast['estimated_total_seconds'] / 3600:.2f} ч после профиля")
    lines += ["", *warnings, "", "Отрицательная ΔNLL означает улучшение. Сравнение при равных входных токенах. "
              "Parallel K8 — приближение, для T0 используется K1. Exact оценивается отдельно. "
              "Интервалы на полном test получены по блокам из восьми соседних окон, 2000 повторов, seed 42. "
              "Один seed не оценивает разброс запусков. При малом эффекте повторите пару с другими seeds и сегментом train. "
              "Проверка локальных split не исключает пересечения с исходным pretraining SmolLM2."]
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    return warnings
