"""Plan and run bounded phases inside an explicitly allocated Slurm job."""

import argparse
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .data import append_jsonl, write_json

EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4")
# Hours for preflight, concurrent E0–E3, E4 DDP, and evaluation including report reserve.
STAGE_HOURS = {15: (2, 8, 2, 3), 20: (2, 12, 3, 3)}


def calibrate(files, seconds_single=43200, seconds_ddp=10800):
    profiles = {row["experiment"]: row for row in (json.loads(path.read_text()) for path in files)}
    if set(profiles) != set(EXPERIMENTS):
        raise ValueError("Calibration requires one representative profile for each of E0–E4")
    shared = ("manifest_sha256", "revision", "batch_tokens", "available_tokens", "runtime", "protocol")
    reference = profiles["E0"]
    if any(row[key] != reference[key] for row in profiles.values() for key in shared):
        raise ValueError("Profile data, model revision, training protocol and hardware must match")
    runtime = reference["runtime"]
    if "A100" not in (runtime["gpu"] or "") or (runtime["gpu_memory_bytes"] or 0) < 75_000_000_000:
        raise ValueError("The matched profile must be measured on 80 GB A100 GPUs")
    training = reference["protocol"]["training"]
    if training["fixed_k"] is not None:
        raise ValueError("Pilot calibration requires the scheduled mix of K")
    speeds = {}
    batch = reference["batch_tokens"]
    ratio = training["k3_per_block"] / 10
    for exp, profile in profiles.items():
        expected_world = 4 if exp == "E4" else 1
        if profile["world_size"] != expected_world or profile["status"] != "success":
            raise ValueError(f"{exp}: calibration requires a completed {expected_world}-GPU profile")
        weights = {"1": 1.0} if exp in {"E0", "E1"} else {"2": 1 - ratio, "3": ratio}
        by_k = profile["step_seconds_by_k"]
        seconds = 0.0
        for k, weight in weights.items():
            if not weight:
                continue
            measured = by_k.get(k)
            if measured is None or not math.isfinite(measured) or measured <= 0:
                raise ValueError(f"{exp}: missing or invalid post-warmup measurement for K={k}")
            seconds += weight * measured
        speeds[exp] = batch / seconds
    target = batch * math.floor(min(
        100_000_000, training["target_max_input_tokens"],
        0.85 * seconds_single * min(speeds[exp] for exp in EXPERIMENTS[:-1]),
        0.85 * seconds_ddp * speeds["E4"], reference["available_tokens"],
    ) / batch)
    if target < batch:
        raise ValueError("Calibration cannot fit one common global batch")
    steps = target // batch
    return {"target_input_tokens": target, "optimizer_steps": steps,
            "warmup_steps": max(1, math.ceil(training["warmup_fraction"] * steps)),
            "throughput_tokens_per_second": speeds, "safety_fraction": .85,
            "seconds_single_gpu": seconds_single, "seconds_E4": seconds_ddp,
            "warning": "Fewer than 3M matched tokens; diagnose throughput before interpreting the pilot" if target < 3e6 else None,
            "profiles": profiles}


def _step_memory_gib():
    value = int(os.getenv("FBT_STEP_MEMORY_GIB", "12"))
    if value < 1:
        raise ValueError("FBT_STEP_MEMORY_GIB must be positive")
    return value


def _step_resources(gpus, cpus):
    return ["srun", "--exact", "--exclusive", "--nodes=1", "--ntasks=1",
            f"--cpus-per-task={cpus}", f"--gres=gpu:{gpus}", f"--mem={gpus * _step_memory_gib()}G",
            "--kill-on-bad-exit=1"]


def slurm_command(gpus, cpus, action, overrides, *, distributed=False):
    runner = [sys.executable]
    if distributed:
        runner += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
    runner += ["-m", "fbt_kv.cli", f"action={action}", *overrides]
    return [*_step_resources(gpus, cpus), *runner]


def _run(commands, deadline, dry_run, events=None):
    processes = []
    statuses = {}

    def record(output, command, status, *, started=None):
        statuses[str(output)] = status
        if events is not None:
            elapsed = None if started is None else time.monotonic() - started
            gpus = next((int(arg.rsplit(":", 1)[1]) for arg in command if arg.startswith("--gres=gpu:")), 0)
            append_jsonl(events, {"output": str(output), "command": command, "status": status, "gpus": gpus,
                                  "elapsed_seconds": elapsed,
                                  "gpu_hours": None if elapsed is None else elapsed * gpus / 3600,
                                  "unix_seconds": time.time()})
    try:
        for command, output in commands:
            print(f"{shlex.join(command)} > {shlex.quote(str(output))} 2>&1", flush=True)
            if dry_run:
                continue
            if time.monotonic() >= deadline:
                record(output, command, "phase_deadline")
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            with output.open("a") as stream:
                try:
                    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                except OSError as exc:
                    stream.write(f"Launch error: {exc}\n")
                    record(output, command, "launch_error", started=started)
                    continue
            processes.append((process, output, command, started))
            record(output, command, "running")
        while processes and time.monotonic() < deadline:
            running = []
            for process, output, command, started in processes:
                code = process.poll()
                if code is None:
                    running.append((process, output, command, started))
                else:
                    record(output, command, code, started=started)
            processes = running
            if processes:
                time.sleep(min(1, max(0, deadline - time.monotonic())))
    finally:
        for process, *_ in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        grace = time.monotonic() + 10
        for process, output, command, started in processes:
            try:
                process.wait(timeout=max(0, grace - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            record(output, command, "phase_deadline" if time.monotonic() >= deadline else "interrupted",
                   started=started)
    return statuses


def _eval_checkpoints(out, dry_run):
    if dry_run:
        return {exp: out / exp / "equal_tokens.pt" for exp in EXPERIMENTS}
    steps = [
        {path.name for path in (out / exp).glob("step_*.pt")
         if path.is_file() and path.stem.removeprefix("step_").isdigit()}
        for exp in EXPERIMENTS
    ]
    common = set.intersection(*steps)
    if common:
        filename = max(common, key=lambda name: int(name.removeprefix("step_").removesuffix(".pt")))
        selected = {}
        for exp in EXPERIMENTS:
            checkpoint = out / exp / filename
            equal_tokens = out / exp / "equal_tokens.pt"
            selected[exp] = equal_tokens if equal_tokens.is_file() and checkpoint.samefile(equal_tokens) else checkpoint
        return selected
    return {exp: path for exp in EXPERIMENTS if (path := out / exp / "equal_tokens.pt").is_file()}


def _evaluate_commands(args, phase_out, eval_options, action, checkpoints):
    for exp, checkpoint in checkpoints.items():
        log = phase_out / f"{exp}.log"
        options = [*args.overrides, *eval_options, f"experiment={exp.lower()}",
                   f"out={phase_out / exp}", f"inference.checkpoint={checkpoint}"]
        yield slurm_command(1, args.cpus_per_gpu, action, options), log


def _eval_phase(args, out, deadline, run):
    checkpoints = _eval_checkpoints(out, args.dry_run)
    if args.exact_only:
        if set(checkpoints) != set(EXPERIMENTS):
            raise FileNotFoundError("Exact comparison requires saved checkpoints for all five experiments")
        for suite, extra in (("natural", []), ("synthetic", ["inference.greedy_limit=64"])):
            options = ["inference.mode=exact", "inference.split=test", "inference.length=2048",
                       "inference.offset=0", "inference.limit=64", f"inference.suite={suite}", *extra]
            jobs = list(_evaluate_commands(args, out / "eval" / f"test_exact_{suite}_2k",
                                           options, "evaluate", checkpoints))
            for start in range(0, len(jobs), 4):
                run(jobs[start:start + 4], deadline)
        return
    tiers = [
        ("natural_exact_16", "evaluate", ["inference.limit=16"]),
        ("synthetic_exact", "evaluate", ["inference.suite=synthetic", "inference.limit=64",
                                         "inference.greedy_limit=8"]),
        ("natural_parallel_2k", "evaluate", ["inference.mode=grid", "inference.limit=64"]),
        ("natural_exact_32", "evaluate", ["inference.offset=16", "inference.limit=32"]),
        ("natural_exact_64", "evaluate", ["inference.offset=32", "inference.limit=64"]),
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
            print(f"Evaluation budget exhausted before {name}", flush=True)
            break
        higher_k = action == "benchmark" and any(opt in {"inference.k=2", "inference.k=3"} for opt in options)
        selected = {exp: path for exp, path in checkpoints.items() if not higher_k or exp not in {"E0", "E1"}}
        commands = list(_evaluate_commands(args, out / "eval" / name, options, action, selected))
        for start in range(0, len(commands), 4):
            run(commands[start:start + 4], deadline)
    time_cap = {exp: out / exp / "time_cap.pt" for exp in EXPERIMENTS
                if (out / exp / "time_cap.pt").exists()}
    if time_cap and time.monotonic() < deadline:
        jobs = list(_evaluate_commands(args, out / "eval" / "time_cap",
                                       ["inference.limit=16"], "evaluate", time_cap))
        for start in range(0, len(jobs), 4):
            run(jobs[start:start + 4], deadline)


def _pilot_config(args):
    from hydra import compose, initialize_config_module

    from .config import training_protocol, validate

    variants = []
    with initialize_config_module(config_module="fbt_kv.conf", version_base=None):
        for exp in EXPERIMENTS:
            cfg = compose(config_name="config", overrides=[*args.overrides, f"experiment={exp.lower()}", "action=train"])
            validate(cfg)
            variants.append(cfg)
    base = variants[0]
    if base.model.tiny or base.data.tiny or base.training.device != "cuda" or base.training.dtype != "bf16":
        raise ValueError("The full pilot requires the real BF16 SmolLM2 training configuration")
    if base.model.attention_backend != "flash_attn2" or base.training.fixed_k is not None:
        raise ValueError("The pilot uses FlashAttention 2 and a calibrated schedule of K")
    if base.training.resume or base.training.profile or base.training.pilot_plan:
        raise ValueError("The launcher controls training.resume, training.profile and training.pilot_plan")
    if any(training_protocol(cfg) != training_protocol(base) for cfg in variants):
        raise ValueError("The matched experiments require one common training protocol")
    for cfg in variants:
        world = 4 if cfg.experiment.id == "E4" else 1
        if cfg.training.global_batch_sequences % (world * cfg.training.micro_batch_sequences):
            raise ValueError(f"{cfg.experiment.id}: effective batch is not divisible by microbatch × world size")
    return base


def _resume_plan(out):
    from zipfile import is_zipfile

    plan_path = out / "preflight" / "pilot_plan.json"
    if not plan_path.is_file():
        archives = (out / "restarts").glob("before-*/preflight/pilot_plan.json")
        plan_path = max(archives, key=lambda path: path.stat().st_mtime, default=plan_path)
    previous = json.loads(plan_path.read_text())
    checkpoints = {}
    for exp in EXPERIMENTS:
        root = out / exp
        if not (root / "metrics.jsonl").exists():
            continue
        checkpoint = root / "resume.pt"
        if not is_zipfile(checkpoint):
            raise ValueError(f"{exp}: missing or incomplete resume checkpoint {checkpoint}")
        status = json.loads((root / "checkpoint_status.json").read_text())
        if status["target_input_tokens"] != previous["target_input_tokens"]:
            raise ValueError(f"{exp}: checkpoint belongs to a different token target")
        checkpoints[exp] = checkpoint
    if not checkpoints:
        raise ValueError(f"No training checkpoints to resume under {out}")
    return previous, checkpoints


def _keep_resume_target(plan, previous):
    target = previous["target_input_tokens"]
    if plan["target_input_tokens"] < target:
        raise ValueError(f"The new allocation fits {plan['target_input_tokens']:,} tokens; "
                         f"resuming requires the original {target:,}-token schedule")
    return {**plan, "capacity_before_resume": plan["target_input_tokens"],
            "target_input_tokens": target, "optimizer_steps": previous["optimizer_steps"],
            "warmup_steps": previous["warmup_steps"]}


def _retained_bytes(checkpoints, parameters, snapshots, export_size):
    retained = 0
    for exp, resume in checkpoints.items():
        retained += min(resume.stat().st_size, 12 * parameters[exp])
        weights = {}
        for path in resume.parent.glob("step_*.pt"):
            stat = path.stat()
            weights[(stat.st_dev, stat.st_ino)] = stat.st_size
        retained += min(sum(weights.values()), snapshots * export_size * parameters[exp])
    return retained


def _check_setup(config, out, need_training, checkpoints):
    from importlib.util import find_spec

    from .pretrained import PARAMETERS, asset_manifest, digest

    model = Path(config.model.local_model_path)
    corpus = Path(config.data.prepared_dir)
    assets = asset_manifest(model)
    if config.model.revision not in (None, assets["revision"]):
        raise ValueError("Configured model revision differs from the offline snapshot")
    for name, checksum in assets["sha256"].items():
        if digest(model / name) != checksum:
            raise ValueError(f"Model asset checksum mismatch: {model / name}")
    train = json.loads((corpus / "train_manifest.json").read_text())
    evaluate = json.loads((corpus / "eval_manifest.json").read_text())
    expected = {(f"{split}_natural_{length}", 64) for split in ("dev", "test") for length in (2048, 4096, 8192)}
    expected.update((f"{split}_synthetic_2048", 64) for split in ("dev", "test"))
    for manifest in (train, evaluate):
        if manifest["tokenizer_revision"] != assets["revision"] or (
            manifest["tokenizer_sha256"] != assets["sha256"]["tokenizer.json"]
        ):
            raise ValueError("Prepared manifests use a different model tokenizer")
    for name, count in sorted(expected):
        if evaluate["sets"][name]["n"] < count:
            raise ValueError(f"Too few held-out samples in {name}")
    batch = config.training.global_batch_sequences * config.training.seq_len
    entry = train["train"]
    available = entry["n"] * entry["length"]
    if entry["length"] != config.training.seq_len or available < config.training.target_max_input_tokens:
        raise ValueError("Prepared training length or token count differs from the launch config")
    for shard in [entry, *evaluate["sets"].values()]:
        for key in ("tokens", "metadata"):
            if digest(corpus / shard[key]) != shard["sha256"][key]:
                raise ValueError(f"Prepared data checksum mismatch: {corpus / shard[key]}")
    if not shutil.which("srun") or any(find_spec(name) is None for name in ("pytest", "matplotlib")):
        raise RuntimeError("The pilot requires Slurm, pytest and Matplotlib in the launch environment")
    from .attention import Attention
    Attention(config.model.attention_backend, config.model.far_backend)
    print(f"Verified offline model {assets['revision']}, {available:,} input tokens, "
          f"{batch:,} tokens per global batch and {len(evaluate['sets'])} evaluation sets.", flush=True)
    if need_training:
        parent = next(path for path in (out, *out.parents) if path.exists())
        free = shutil.disk_usage(parent).free
        export_size = 2 if config.inference.dtype == "bf16" else 4
        max_snapshots = len(set(config.training.checkpoint_fractions) | {1.0}) + 1
        retained_per_param = 12 + max_snapshots * export_size
        single_param_count = sum(PARAMETERS[exp] for exp in EXPERIMENTS[:-1])
        persistent = sum(PARAMETERS.values()) * retained_per_param
        peak = max(single_param_count * (retained_per_param + 12), persistent + PARAMETERS["E4"] * 12)
        retained = _retained_bytes(checkpoints, PARAMETERS, max_snapshots, export_size)
        persistent -= retained
        peak -= retained
        if free < persistent:
            raise OSError(f"{parent}: {free / 2**30:.1f} GiB free; checkpoints may require "
                          f"{persistent / 2**30:.1f} GiB before temporary writes")
        print(f"Checkpoint filesystem: {free / 2**30:.1f} GiB free, "
              f"estimated {persistent / 2**30:.1f} GiB additional storage and {peak / 2**30:.1f} GiB "
              f"with concurrent atomic writes.", flush=True)
        if free < peak:
            print("Available disk is below the estimated checkpoint peak.", flush=True)


def _check_allocation(cpus):
    if not os.getenv("SLURM_JOB_ID"):
        raise ValueError("Allocate four GPUs through Slurm and run the pilot with --execute")
    nodes = int(os.getenv("SLURM_JOB_NUM_NODES", os.getenv("SLURM_NNODES", "1")))
    count = os.getenv("SLURM_GPUS_ON_NODE")
    if count is None:
        count = str(len(os.getenv("SLURM_JOB_GPUS", "").split(","))) if os.getenv("SLURM_JOB_GPUS") else "0"
    if nodes != 1 or count != "4":
        raise ValueError("The pilot expects one Slurm node with exactly four allocated GPUs")
    allocated_cpus = os.getenv("SLURM_CPUS_PER_TASK")
    if allocated_cpus and int(allocated_cpus) < 4 * cpus:
        raise ValueError(f"The pilot needs at least {4 * cpus} CPUs in this allocation")
    allocated_memory = os.getenv("SLURM_MEM_PER_NODE", "")
    total_gib = 4 * _step_memory_gib()
    if allocated_memory.isdigit() and 0 < int(allocated_memory) < 1024 * total_gib:
        raise ValueError(f"Slurm allocation must provide at least {total_gib} GiB host RAM for concurrent steps")


def pilot(args):
    out = Path(args.out).resolve()
    config = _pilot_config(args)
    start = time.monotonic()
    previous, checkpoints = (None, {})
    if args.resume:
        previous, checkpoints = _resume_plan(out)
    if not args.dry_run and not args.resume and args.stage in {"all", "preflight"}:
        must_be_new = out if args.stage == "all" else out / "preflight"
        if must_be_new.exists() and any(must_be_new.iterdir()):
            raise FileExistsError(f"Use a fresh output directory for {args.stage}: {must_be_new}")
    if args.check:
        _check_setup(config, out, args.stage in {"all", "train"}, checkpoints)
        return
    if not args.dry_run:
        _check_allocation(args.cpus_per_gpu)
        _check_setup(config, out, args.stage in {"all", "train"}, checkpoints)
    report_command = [sys.executable, "-m", "fbt_kv.cli", "action=report",
                      f"report_root={out}", f"out={out / 'report'}"]
    statuses = {}
    phase_prefix = "exact_eval" if args.exact_only else "phase"
    events = None if args.dry_run else out / f"{phase_prefix}_events.jsonl"

    def run(commands, deadline):
        statuses.update(_run(commands, deadline, args.dry_run, events))
        if not args.dry_run:
            write_json(out / f"{phase_prefix}_status.json", statuses)

    initial, single, ddp, evaluation = (hours * 3600 for hours in STAGE_HOURS.get(args.total_hours, STAGE_HOURS[20]))
    if args.stage in {"all", "preflight", "train"}:
        print(f"{args.total_hours:g}h pilot budget: preflight {initial // 3600}h, "
              f"E0–E3 {single // 3600}h concurrently, E4 {ddp // 3600}h, "
              f"evaluation and reserve {evaluation // 3600}h", flush=True)
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if previous is not None:
            archive = out / "restarts" / f"before-{os.environ['SLURM_JOB_ID']}"
            archive.mkdir(parents=True)
            for name in ("preflight", "pilot_environment.json", "phase_status.json", "phase_events.jsonl"):
                path = out / name
                if path.exists():
                    path.rename(archive / name)
            print(f"Archived previous scheduler metadata to {archive}", flush=True)
        environment_file = "exact_eval_environment.json" if args.exact_only else "pilot_environment.json"
        write_json(out / environment_file, {"command": sys.argv, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                                                     "start_unix_seconds": time.time(),
                                                     "total_hours": args.total_hours,
                                                     "resumed_experiments": sorted(checkpoints),
                                                     "budget_seconds": {"preflight": initial, "E0-E3": single,
                                                                        "E4": ddp, "evaluation": evaluation}})
    if args.stage in {"all", "preflight"}:
        profile_root = out / "preflight"
        print("Preflight 0–2 h: CUDA differential tests followed by representative E0–E4 profiles", flush=True)
        asset = config.model.local_model_path
        smoke_test = [*_step_resources(1, args.cpus_per_gpu),
                      "env", "FBT_REQUIRE_CUDA=1", "FBT_REAL_GPU=1", f"FBT_MODEL_PATH={asset}",
                      sys.executable, "-m", "pytest", "-q", "-rs", "tests/test_cuda.py"]
        smoke_log = profile_root / "cuda_tests.log"
        run([(smoke_test, smoke_log)], start + min(900, initial))
        if not args.dry_run and statuses[str(smoke_log)] != 0:
            raise RuntimeError("CUDA preflight differential tests failed")
        batch_tokens = config.training.seq_len * config.training.global_batch_sequences
        if args.profile_batch_tokens is not None and args.profile_batch_tokens != batch_tokens:
            raise ValueError("--profile-batch-tokens must match the configured effective batch")
        target = (20 + config.training.profile_warmup_steps) * batch_tokens
        commands = []
        for exp in EXPERIMENTS:
            n = 4 if exp == "E4" else 1
            base = profile_root / exp
            options = [*args.overrides, f"experiment={exp.lower()}", f"out={base}", "training.profile=true",
                       f"training.target_input_tokens={target}", "training.max_wall_seconds=3300",
                       "training.save_margin_seconds=15"]
            commands.append((slurm_command(n, n * args.cpus_per_gpu, "train", options, distributed=n > 1),
                             profile_root / f"{exp}.log"))
        run(commands[:4], start + initial - 1500)
        run(commands[4:], start + initial)
        plan_file = profile_root / "pilot_plan.json"
        if args.dry_run:
            print(f"Calibrate common N* from all E0–E4 profile.json files → {plan_file}", flush=True)
        else:
            plan = calibrate([profile_root / exp / "profile.json" for exp in EXPERIMENTS], single, ddp)
            if previous is not None:
                plan = _keep_resume_target(plan, previous)
            write_json(plan_file, plan)
            print(f"Calibrated N*={plan['target_input_tokens']:,} tokens: {plan_file}", flush=True)
    if args.stage in {"all", "train"}:
        if args.stage != "all":
            initial = 0
        print("Main training: E0–E3 concurrently on one GPU each, then E4 on four GPUs", flush=True)
        plan_file = out / "preflight" / "pilot_plan.json"
        if not args.dry_run:
            if not plan_file.is_file():
                raise FileNotFoundError(f"Missing {plan_file}")
            plan = json.loads(plan_file.read_text())
            if (plan["seconds_single_gpu"], plan["seconds_E4"]) != (single, ddp):
                raise ValueError(f"{plan_file} was calibrated for a different wall-time budget")
            if plan.get("warning") and not args.allow_small_target:
                raise RuntimeError(f"{plan['warning']}. Review {plan_file} before starting training.")
        commands = []
        for exp in EXPERIMENTS:
            n = 4 if exp == "E4" else 1
            remaining = ddp if n == 4 else single
            values = [*args.overrides, f"experiment={exp.lower()}", f"out={out / exp}",
                      f"training.pilot_plan={plan_file}", f"training.max_wall_seconds={remaining}"]
            if exp in checkpoints:
                values.append(f"training.resume={checkpoints[exp]}")
            commands.append((slurm_command(n, n * args.cpus_per_gpu, "train", values, distributed=n > 1),
                             out / "logs" / f"{exp}.log"))
        during = min(start + initial + single, time.monotonic() + single)
        run(commands[:4], during)
        next_deadline = min(start + initial + single + ddp, time.monotonic() + ddp)
        run(commands[4:], next_deadline)
    if args.stage in {"all", "evaluate"}:
        print("Evaluation: aligned exact 2K, synthetic, K-pass, and KV benchmarks; reserve for pending work", flush=True)
        end = min(start + args.total_hours * 3600, time.monotonic() + evaluation)
        _eval_phase(args, out, end - 120, run)
        run([(report_command, out / "logs" / "report.log")], end - 10)
        if args.exact_only and not args.dry_run and any(code != 0 for code in statuses.values()):
            raise RuntimeError(f"Exact evaluation incomplete; see {out / 'exact_eval_status.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/pilot")
    parser.add_argument("--stage", choices=("all", "preflight", "train", "evaluate"), default="all")
    parser.add_argument("--total-hours", type=float, default=20)
    parser.add_argument("--cpus-per-gpu", type=int, default=6)
    parser.add_argument("--profile-batch-tokens", type=int, help="Assert the effective calibration batch in tokens")
    parser.add_argument("--allow-small-target", action="store_true", help="Use a calibrated N* below 3M after review")
    parser.add_argument("--exact-only", action="store_true",
                        help="Evaluate all five saved checkpoints on the full exact 2K test sets")
    parser.add_argument("--resume", action="store_true", help="Reprofile in a new slot and continue saved training states")
    launch = parser.add_mutually_exclusive_group(required=True)
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--check", action="store_true", help="Verify model, prepared data and filesystem on CPU")
    launch.add_argument("--execute", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides shared by all stages")
    args = parser.parse_args()
    if args.exact_only and args.stage != "evaluate":
        parser.error("--exact-only requires --stage evaluate")
    if args.resume and args.stage != "all":
        parser.error("--resume is for a full pilot restart")
    if args.stage != "evaluate" and args.total_hours not in STAGE_HOURS:
        parser.error("Use --total-hours 15 or 20 for the pilot, preflight or training.")
    if not math.isfinite(args.total_hours) or args.total_hours <= 0:
        parser.error("--total-hours must be positive and finite")
    if args.cpus_per_gpu < 1 or (args.profile_batch_tokens is not None and args.profile_batch_tokens < 1):
        parser.error("CPU count and effective token batch must be positive")
    pilot(args)


if __name__ == "__main__":
    main()
