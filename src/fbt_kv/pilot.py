"""Plan and run bounded phases inside an explicitly allocated Slurm job."""

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from .data import write_json

EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4")


def calibrate(files, seconds_single=43200, seconds_ddp=10800):
    profiles = {row["experiment"]: row for row in (json.loads(path.read_text()) for path in files)}
    if set(profiles) != set(EXPERIMENTS):
        raise ValueError("Calibration requires one representative profile for each of E0–E4")
    shared = ("manifest_sha256", "revision", "seed", "batch_tokens", "available_tokens", "dtype", "seq_len",
              "global_batch_sequences", "attention_backend", "far_backend", "k3_per_block")
    if any(len({row[key] for row in profiles.values()}) != 1 for key in shared):
        raise ValueError("Profile data, model revision, K schedule, and effective batch must match")
    speeds = {}
    batch = profiles["E0"]["batch_tokens"]
    for exp, profile in profiles.items():
        expected_world = 4 if exp == "E4" else 1
        if profile["world_size"] != expected_world or profile["status"] != "success" or profile["device"] == "cpu":
            raise ValueError(f"{exp}: calibration requires a completed {expected_world}-GPU profile")
        by_k = profile["step_seconds_by_k"]
        ratio = profile["k3_per_block"] / 10
        seconds = by_k["1"] if exp in {"E0", "E1"} else (
            (1 - ratio) * by_k.get("2", 0) + ratio * by_k.get("3", 0)
        )
        if exp in {"E2", "E3", "E4"} and ((ratio > 0 and "3" not in by_k) or (ratio < 1 and "2" not in by_k)):
            raise ValueError(f"{exp}: profile must include each K scheduled by the pilot")
        speeds[exp] = batch / seconds
    target = batch * math.floor(min(
        100_000_000, 0.85 * seconds_single * min(speeds[exp] for exp in EXPERIMENTS[:-1]),
        0.85 * seconds_ddp * speeds["E4"], profiles["E0"]["available_tokens"],
    ) / batch)
    if target < batch:
        raise ValueError("Calibration cannot fit one common global batch")
    steps = target // batch
    return {"target_input_tokens": target, "optimizer_steps": steps,
            "warmup_steps": max(1, math.ceil(.02 * steps)), "throughput_tokens_per_second": speeds,
            "safety_fraction": .85, "seconds_single_gpu": seconds_single, "seconds_E4": seconds_ddp,
            "warning": "Fewer than 3M matched tokens; diagnose throughput before interpreting the pilot" if target < 3e6 else None,
            "profiles": profiles}


def slurm_command(gpus, cpus, action, overrides, *, distributed=False):
    runner = [sys.executable]
    if distributed:
        runner += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
    runner += ["-m", "fbt_kv.cli", f"action={action}", *overrides]
    return [
        "srun", "--exact", "--exclusive", "--nodes=1", "--ntasks=1",
        f"--cpus-per-task={cpus}", f"--gres=gpu:{gpus}", "--kill-on-bad-exit=1", *runner,
    ]


def _run(commands, deadline, dry_run):
    processes = []
    statuses = {}
    for command, output in commands:
        print(f"{shlex.join(command)} > {shlex.quote(str(output))} 2>&1", flush=True)
        if dry_run:
            continue
        if time.monotonic() >= deadline:
            statuses[str(output)] = "phase_deadline"
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        processes.append((process, output))
    for process, output in processes:
        try:
            statuses[str(output)] = process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            statuses[str(output)] = "phase_deadline"
            process.send_signal(signal.SIGTERM)
    for process, output in processes:
        if statuses[str(output)] == "phase_deadline":
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return statuses


def _eval_checkpoints(out, dry_run):
    if dry_run:
        return {exp: out / exp / "equal_tokens.pt" for exp in EXPERIMENTS}
    steps = [{path.stem for path in (out / exp).glob("step_*.pt")} for exp in EXPERIMENTS]
    common = set.intersection(*steps)
    if common:
        tag = max(common)
        return {exp: out / exp / ("equal_tokens.pt" if (out / exp / "equal_tokens.pt").exists()
                                  and (out / exp / tag).samefile(out / exp / "equal_tokens.pt")
                                  else tag + ".pt") for exp in EXPERIMENTS}
    return {exp: path for exp in EXPERIMENTS if (path := out / exp / "equal_tokens.pt").exists()}


def _evaluate_commands(args, phase_out, eval_options, action, checkpoints):
    for exp, checkpoint in checkpoints.items():
        log = phase_out / f"{exp}.log"
        options = [*args.overrides, *eval_options, f"experiment={exp.lower()}",
                   f"out={phase_out / exp}", f"inference.checkpoint={checkpoint}"]
        yield slurm_command(1, args.cpus_per_gpu, action, options), log


def _eval_phase(args, out, deadline, statuses):
    checkpoints = _eval_checkpoints(out, args.dry_run)
    tiers = [
        ("natural_exact_16", "evaluate", ["inference.limit=16"]),
        ("synthetic_exact", "evaluate", ["inference.suite=synthetic", "inference.limit=64",
                                         "inference.greedy_limit=8"]),
        ("natural_parallel_2k", "evaluate", ["inference.mode=grid", "inference.limit=64"]),
        ("natural_exact_32", "evaluate", ["inference.limit=32"]),
        ("natural_exact_64", "evaluate", ["inference.limit=64"]),
        ("natural_parallel_4k", "evaluate", ["inference.mode=grid", "inference.length=4096", "inference.limit=16"]),
        ("natural_parallel_8k", "evaluate", ["inference.mode=grid", "inference.length=8192", "inference.limit=16"]),
        ("approx_continue", "evaluate", ["inference.mode=approx", "inference.k=3", "inference.limit=16"]),
    ]
    benchmark_options = [(b, t, k) for b in (1, 8, 32) for t in (2048, 8192, 4096) for k in (1, 2, 3)]
    primary_bench = [(b, t, 1) for b in (1, 8) for t in (2048, 8192)]
    benchmark_options = primary_bench + [case for case in benchmark_options if case not in primary_bench]
    measurements = [
        (f"benchmark_b{b}_t{t}_k{k}", "benchmark", [
            f"inference.batch_size={b}", f"inference.bench_capacity={t}",
            f"inference.k={k}", "inference.mode=parallel",
        ]) for b, t, k in benchmark_options
    ]
    measurements += [("benchmark_exact_short", "benchmark", ["inference.mode=exact", "inference.batch_size=1",
                                                               "inference.bench_capacity=512"])]
    work = tiers[:3] + measurements[:4] + tiers[3:] + measurements[4:]
    for name, action, options in work:
        if not args.dry_run and time.monotonic() >= deadline:
            statuses["eval_skipped_from"] = name
            break
        higher_k = action == "benchmark" and any(opt in {"inference.k=2", "inference.k=3"} for opt in options)
        selected = {exp: path for exp, path in checkpoints.items() if not higher_k or exp not in {"E0", "E1"}}
        commands = list(_evaluate_commands(args, out / "eval" / name, options, action, selected))
        for start in range(0, len(commands), 4):
            statuses.update(_run(commands[start:start + 4], deadline, args.dry_run))
    time_cap = {exp: out / exp / "time_cap.pt" for exp in EXPERIMENTS
                if (out / exp / "time_cap.pt").exists()}
    if time_cap and time.monotonic() < deadline:
        jobs = list(_evaluate_commands(args, out / "eval" / "time_cap",
                                       ["inference.limit=16"], "evaluate", time_cap))
        for start in range(0, len(jobs), 4):
            statuses.update(_run(jobs[start:start + 4], deadline, args.dry_run))


def pilot(args):
    out = Path(args.out).resolve()
    if not args.dry_run and not os.getenv("SLURM_JOB_ID"):
        raise ValueError("Allocate four GPUs through Slurm and run the pilot with --execute")
    start = time.monotonic()
    report_command = [sys.executable, "-m", "fbt_kv.cli", "action=report",
                      f"report_root={out}", f"out={out / 'report'}"]
    statuses = {}
    initial = 2 * 3600
    single = 12 * 3600
    ddp = 3 * 3600
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "pilot_environment.json", {"command": sys.argv, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                                                     "start_unix_seconds": time.time()})
    if args.stage in {"all", "preflight"}:
        profile_root = out / "preflight"
        print("Preflight 0–2 h: CUDA differential tests followed by representative E0–E4 profiles", flush=True)
        asset = next((value.split("=", 1)[1] for value in reversed(args.overrides)
                      if value.startswith("model.local_model_path=")), "data/model")
        smoke_test = ["srun", "--exact", "--exclusive", "--nodes=1", "--ntasks=1",
                      f"--cpus-per-task={args.cpus_per_gpu}", "--gres=gpu:1", "--kill-on-bad-exit=1",
                      "env", "FBT_REQUIRE_CUDA=1", "FBT_REAL_GPU=1", f"FBT_MODEL_PATH={asset}",
                      sys.executable, "-m", "pytest", "-q", "-rs", "tests/test_cuda.py"]
        initial_tests = _run([(smoke_test, profile_root / "cuda_tests.log")], start + min(900, initial), args.dry_run)
        statuses.update(initial_tests)
        if any(value != 0 for value in initial_tests.values()):
            write_json(out / "phase_status.json", statuses)
            raise RuntimeError("CUDA preflight differential tests failed")
        target = 22 * args.profile_batch_tokens
        commands = []
        for exp in EXPERIMENTS:
            n = 4 if exp == "E4" else 1
            base = profile_root / exp
            options = [*args.overrides, f"experiment={exp.lower()}", f"out={base}", "training.profile=true",
                       f"training.target_input_tokens={target}", "training.max_wall_seconds=3300",
                       "training.save_margin_seconds=15"]
            commands.append((slurm_command(n, n * args.cpus_per_gpu, "train", options, distributed=n > 1),
                             profile_root / f"{exp}.log"))
        statuses.update(_run(commands[:4], start + initial - 1500, args.dry_run))
        statuses.update(_run(commands[4:], start + initial, args.dry_run))
        plan_file = profile_root / "pilot_plan.json"
        if args.dry_run:
            print(f"Calibrate common N* from all E0–E4 profile.json files → {plan_file}", flush=True)
        else:
            plan = calibrate([profile_root / exp / "profile.json" for exp in EXPERIMENTS], single, ddp)
            write_json(plan_file, plan)
    if args.stage in {"all", "train"}:
        if args.stage != "all":
            initial = 0
        print("Main training: E0–E3 concurrently on one GPU each, then E4 on four GPUs", flush=True)
        plan_file = out / "preflight" / "pilot_plan.json"
        if not args.dry_run and not plan_file.is_file():
            raise FileNotFoundError(f"Missing {plan_file}")
        commands = []
        for exp in EXPERIMENTS:
            n = 4 if exp == "E4" else 1
            remaining = ddp if n == 4 else single
            values = [*args.overrides, f"experiment={exp.lower()}", f"out={out / exp}",
                      f"training.pilot_plan={plan_file}", f"training.max_wall_seconds={remaining}"]
            commands.append((slurm_command(n, n * args.cpus_per_gpu, "train", values, distributed=n > 1),
                             out / "logs" / f"{exp}.log"))
        during = min(start + initial + single, time.monotonic() + single)
        statuses.update(_run(commands[:4], during, args.dry_run))
        next_deadline = min(start + initial + single + ddp, time.monotonic() + ddp)
        statuses.update(_run(commands[4:], next_deadline, args.dry_run))
    if args.stage in {"all", "evaluate"}:
        print("Evaluation: aligned exact 2K, synthetic, K-pass, and KV benchmarks; reserve for pending work", flush=True)
        end = min(start + args.total_hours * 3600, time.monotonic() + 3 * 3600)
        _eval_phase(args, out, end - 120, statuses)
        statuses.update(_run([(report_command, out / "logs" / "report.log")], end - 10, args.dry_run))
    if not args.dry_run:
        write_json(out / "phase_status.json", statuses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/pilot")
    parser.add_argument("--stage", choices=("all", "preflight", "train", "evaluate"), default="all")
    parser.add_argument("--total-hours", type=float, default=20)
    parser.add_argument("--cpus-per-gpu", type=int, default=6)
    parser.add_argument("--profile-batch-tokens", type=int, default=32768)
    launch = parser.add_mutually_exclusive_group(required=True)
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--execute", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides shared by all stages")
    args = parser.parse_args()
    if args.stage == "all" and args.total_hours != 20:
        parser.error("The full pilot is a 20-hour allocation. Run a separate stage for other budgets.")
    if args.cpus_per_gpu < 1 or args.profile_batch_tokens < 1:
        parser.error("CPU count and effective token batch must be positive")
    pilot(args)


if __name__ == "__main__":
    main()
