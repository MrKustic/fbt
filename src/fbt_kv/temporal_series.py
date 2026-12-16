"""One Slurm allocation, sequential DDP runs and a shared absolute deadline."""
import argparse
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from .budget import budget_for, schedule_for
from .config import TEMPORAL_IDS, validate
from .data import write_json
from .packed import MANIFEST, verify_packed
from .pretrained import digest
from .scratch_train import differences
from .temporal_assets import verify_temporal
from .temporal_report import report
from .temporal_training import code_hash, signature

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = [v.lower() for v in TEMPORAL_IDS]
CANDIDATES = (500_000_000, 250_000_000, 200_000_000, 100_000_000)
EVAL_RESERVE = 3600
SAVE_MARGIN = 180


def args_for(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "dry-run", "submit", "submit-eval", "profile", "run", "eval", "report"):
        modes.add_argument("--" + mode, action="store_const", const=mode, dest="mode")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--gpus", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--minutes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--mem", default="96G")
    parser.add_argument("--gres", default="gpu", help="GRES prefix, e.g. gpu:a100")
    parser.add_argument("--partition")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exact", type=int, choices=[8, 32], default=8)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--budget", choices=["auto", "fixed"], default="fixed")
    budget.add_argument("--tokens", type=int)
    args = parser.parse_args(argv)
    args.variants = args.variants.lower().split(",")
    if len(set(args.variants)) != len(args.variants) or not set(args.variants) <= set(VARIANTS):
        parser.error("Select distinct variants from t0,t1,t2,t4,t6")
    if args.minutes * 60 <= SAVE_MARGIN or args.micro < 1 or args.seed < 0:
        parser.error("Allow more than three minutes for the save margin, positive microbatch and nonnegative seed")
    if args.budget == "auto" and args.variants != VARIANTS:
        parser.error("Auto planning requires the entire ordered series")
    if args.tokens is None:
        args.tokens = 250_000_000
    if args.tokens <= 0:
        parser.error("Expected positive --tokens")
    args.out = args.out.resolve()
    return args


def overrides(args, variant, target):
    return [f"experiment={variant}", f"training.world_size={args.gpus}", f"training.seed={args.seed}",
            f"training.micro_batch_sequences={args.micro}", f"training.target_input_tokens={target}"]


def configuration(args, variant, target):
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).parent / "conf")):
        cfg = compose(config_name="temporal135", overrides=overrides(args, variant, target))
    validate(cfg)
    return cfg


def forecast(budget, speeds, remaining, overhead=0.15):
    seconds = {v: budget.effective / speed for v, speed in speeds.items()}
    updates = sum(seconds.values())
    return {"train_seconds": seconds, "total_update_seconds": updates,
            "reserved_train_fraction": overhead, "eval_reserve_seconds": EVAL_RESERVE,
            "estimated_total_seconds": updates / (1 - overhead) + EVAL_RESERVE,
            "fits": updates <= max(0, remaining - EVAL_RESERVE) * (1 - overhead)}


def select_budget(cfg, available, speeds, remaining, overhead=.15):
    tried = {}
    if set(speeds) != set(VARIANTS) or any(not 0 < speed < float("inf") for speed in speeds.values()):
        raise ValueError("Need five complete finite measured speeds")
    for candidate in CANDIDATES:
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        cfg.target_input_tokens = candidate
        budget = budget_for(cfg)
        estimate = forecast(budget, speeds, remaining, overhead)
        tried[str(candidate)] = estimate
        if budget.effective <= available and estimate["fits"]:
            return budget, tried
    return None, tried


def location(args, phase, variant):
    return args.out / phase / variant.upper() / f"seed{args.seed}"


def read(path):
    return json.loads(path.read_text())


def slurm(args, argv, eval_only):
    mode = "--submit-eval" if eval_only else "--submit"
    worker = ["exec", "bash", str(ROOT / "scripts/temporal_135m.sh")]
    worker.extend("--eval" if a == mode and eval_only else "--run" if a in (mode, "--dry-run") else a for a in argv)
    # The absolute output survives sbatch's spool directory.
    worker = [f"--out={args.out}" if a.startswith("--out=") else a for a in worker]
    if "--out" in worker:
        worker[worker.index("--out") + 1] = str(args.out)
    cmd = ["sbatch", "--nodes=1", "--ntasks=1", f"--cpus-per-task={args.gpus * 6}",
           f"--mem={args.mem}", f"--gres={args.gres}:{args.gpus}", f"--time={args.minutes}",
           "--signal=B:USR1@240", "--job-name=temporal135", f"--chdir={ROOT}",
           f"--output={args.out}/slurm/%j.log", "--wrap=" + shlex.join(worker)]
    if args.partition:
        cmd.append("--partition=" + args.partition)
    return cmd


def torchrun(args):
    return ["srun", "--nodes=1", "--ntasks=1", "--kill-on-bad-exit=1", f"--cpus-per-task={args.gpus * 6}",
            f"--gres={args.gres}:{args.gpus}", sys.executable, "-m", "torch.distributed.run",
            "--standalone", f"--nproc-per-node={args.gpus}", "-m"]


def train_command(args, variant, target, seconds, *, profile=False, resume=False):
    directory = location(args, "profiles" if profile else "runs", variant)
    command = torchrun(args) + ["fbt_kv.cli", "--config-name", "temporal135", "action=train",
                               f"out={directory}", *overrides(args, variant, target),
                               f"training.max_wall_seconds={seconds}"]
    if profile:
        command.append("training.measure_steps=20")
    if resume:
        command.append(f"training.resume={directory}/resume.pt")
    return command


def preflight(args):
    cfg = configuration(args, args.variants[0], args.tokens if args.budget == "fixed" else CANDIDATES[-1])
    assets = verify_temporal(cfg.assets)
    manifest = verify_packed(cfg, assets)
    available = manifest["sets"]["train"]["input_tokens"]
    if cfg.training.seq_len != 2048 or any(manifest["sets"][s]["input_tokens"] < 1572864 for s in ("dev", "test")):
        raise ValueError("Series needs T=2048, 768 dev and test windows")
    params = {}
    for variant in args.variants:
        variant_cfg = configuration(args, variant, cfg.training.target_input_tokens)
        params[variant] = OmegaConf.to_container(variant_cfg, resolve=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    identity = {"version": 1, "code_hash": code_hash(), "git": git.stdout.strip(), "variants": args.variants,
                "gpus": args.gpus, "micro": args.micro, "seed": args.seed, "budget_mode": args.budget,
                "requested": args.tokens if args.budget == "fixed" else "auto",
                "assets": assets["sha256"], "manifest": digest(Path(cfg.data.prepared_dir) / MANIFEST),
                "config_hash": signature(params), "out": str(args.out)}
    parent = next(p for p in (args.out, *args.out.parents) if p.is_dir())
    # Four snapshots, one possible partial, AdamW resume + atomic replacement and slack.
    required = (len(args.variants) * 9 + 2) * 2**30
    if args.mode in {"eval", "submit-eval"}:
        required = 2**30
    elif args.resume:
        used = sum(p.stat().st_size for p in (args.out / "runs").glob("T*/seed*/step_*.pt"))
        used += sum(p.stat().st_size for p in (args.out / "runs").glob("T*/seed*/resume.pt"))
        required = max(3 * 2**30, required - used)
    if shutil.disk_usage(parent).free < required:
        raise ValueError(f"Need {required / 2**30:.1f} GiB free under {parent}")
    return cfg, identity, available


def checked_plan(path, identity):
    plan = read(path)
    expected = plan.pop("plan_sha256")
    if signature(plan) != expected:
        raise ValueError("Series plan checksum mismatch")
    mismatch = differences(plan["identity"], identity)
    if mismatch:
        raise ValueError(f"Series resume differs: {mismatch}")
    return plan


def run_series(args, cfg, identity, available, deadline, stop):
    root = args.out
    path = root / "series_plan.json"
    status_path = root / "series_status.json"

    def status(phase, variant=None, **details):
        write_json(status_path, {"status": phase, "variant": variant, **details})

    def remaining():
        return int(deadline - time.time())

    if args.mode == "profile" and path.exists():
        raise ValueError("This series already has a plan. Choose a new --out for profiling")
    if args.mode == "eval" or (args.resume and path.exists()):
        plan = checked_plan(path, identity)
    else:
        profiles = {}
        estimates = {}
        if args.budget == "auto" or args.mode == "profile":
            for variant in args.variants:
                directory = location(args, "profiles", variant)
                profile_path = directory / "profile.json"
                if profile_path.exists() and args.resume and read(profile_path)["status"] == "profile_complete":
                    profiles[variant] = read(profile_path)
                    continue
                if stop.exists() or remaining() <= SAVE_MARGIN:
                    return status("partial", variant, phase_name="profile")
                if directory.exists() and args.resume:
                    directory.rename(directory.with_name(directory.name + "-partial-" + uuid4().hex))
                status("profiling", variant)
                subprocess.run(train_command(args, variant, cfg.training.target_input_tokens, remaining(), profile=True),
                               check=True)
                profile = read(profile_path)
                if profile["status"] != "profile_complete" or profile["measured_steps"] != 20:
                    return status("partial", variant, phase_name="profile")
                profiles[variant] = profile
            if len({profile["initial_fingerprint"] for profile in profiles.values()}) != 1:
                raise ValueError("Initial pretrained backbone differs across profiles")
            if args.mode == "profile":
                return status("profile_complete")
        if stop.exists() or remaining() <= SAVE_MARGIN:
            return status("partial", phase_name="planning")
        if args.budget == "auto":
            speeds = {v: p["measured_node_input_tokens_per_second"] for v, p in profiles.items()}
            overhead = max(.15, max(p["other_host_seconds"] / (p["timed_update_seconds"] +
                           p["other_host_seconds"]) for p in profiles.values()))
            budget, estimates = select_budget(cfg.training, available, speeds, remaining(), overhead)
            if budget is None:
                return status("insufficient_time", forecasts=estimates, recommendation="Split variants across slots")
        else:
            budget = budget_for(cfg.training)
        assumptions = {
                    "eval_reserve_seconds_auto": EVAL_RESERVE, "minimum_train_overhead_fraction_auto": .15,
                    "unmeasured_costs": ["checkpoint", "dev K4", "test K8", "exact replay"],
                    "training_deadline": "remaining slot minus checkpoint margin; evaluation can resume separately"}
        plan = {"identity": identity, "assumptions": assumptions,
                "budget": asdict(budget), "schedule": asdict(schedule_for(cfg.training, budget)),
                "profiles": profiles, "forecasts": estimates, "remaining_seconds_at_plan": remaining(),
                "settings": {v: OmegaConf.to_container(configuration(args, v, budget.requested), resolve=True)
                             for v in args.variants},
                "paths": {v: str(location(args, "runs", v)) for v in args.variants}}
        write_json(path, {**plan, "plan_sha256": signature(plan)})

    target = plan["budget"]["requested"]
    if args.mode != "eval":
        reference = None
        for variant in args.variants:
            directory = location(args, "runs", variant)
            run_status = directory / "status.json"
            info = read(run_status) if run_status.exists() else {}
            if info.get("status") != "success":
                if stop.exists() or remaining() <= SAVE_MARGIN:
                    return status("partial", variant)
                status("training", variant)
                subprocess.run(train_command(args, variant, target, remaining(),
                                             resume=(directory / "resume.pt").is_file()), check=True)
                info = read(run_status)
                if info["status"] != "success":
                    return status("partial", variant, reason=info.get("reason"))
            if info["input_tokens_seen"] != plan["budget"]["effective"] or not (directory / "equal_tokens.pt").is_file():
                raise ValueError(f"Incomplete final snapshot for {variant}")
            fingerprint = (info["initial_fingerprint"], info["comparison_signature"])
            if reference is not None and reference != fingerprint:
                raise ValueError("Training protocol or initial weights differ across variants")
            reference = fingerprint

    status("pending", phase_name="evaluation")
    for extended in (False, True):
        for variant in args.variants:
            run, out = location(args, "runs", variant), location(args, "eval", variant)
            if not (run / "equal_tokens.pt").exists() or read(run / "status.json")["status"] != "success":
                raise ValueError(f"Finish training {variant} before evaluation")
            if stop.exists() or remaining() <= SAVE_MARGIN:
                report(root, root / "report")
                return status("pending", variant, phase_name="evaluation")
            command = torchrun(args) + ["fbt_kv.temporal_eval", "--run", str(run), "--out", str(out),
                       "--exact", str(32 if extended else args.exact), "--deadline", str(deadline - SAVE_MARGIN)]
            if extended:
                command.append("--extended")
            subprocess.run(command, check=True)
            if any(read(out / f"rank-{r}.json")["status"] != "success" for r in range(args.gpus)):
                report(root, root / "report")
                return status("pending", variant, phase_name="evaluation")
        warnings = report(root, root / "report")
        if not warnings or args.exact == 32:
            break
    status("success", warnings=warnings)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = args_for(argv)
    if args.mode == "report":
        if not (args.out / "runs").is_dir():
            raise ValueError("Expected an existing series root with runs/")
        with (args.out / ".series.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            report(args.out, args.out / "report")
        return
    deadline = time.time() + args.minutes * 60
    slurm_end = int(os.getenv("SLURM_JOB_END_TIME") or 0)
    if slurm_end:
        deadline = min(deadline, slurm_end)
    path = args.out / "series_plan.json"
    eval_only = args.mode in {"submit-eval", "eval"}
    if eval_only:
        original = read(path)["identity"]
        args.variants, args.seed = original["variants"], original["seed"]
        args.micro, args.budget = original["micro"], original["budget_mode"]
        if args.budget == "fixed":
            args.tokens = original["requested"]
        eval_gpus, args.gpus = args.gpus, original["gpus"]
    cfg, identity, available = preflight(args)
    if eval_only:
        args.gpus = eval_gpus
    active = args.out / "series_identity.json"
    if active.exists() and args.mode not in {"check", "dry-run"}:
        mismatch = differences(read(active), identity)
        if mismatch or not (args.resume or eval_only):
            raise ValueError(f"Existing series, check --resume and settings: {mismatch}")
    if path.exists() and (args.resume or eval_only):
        checked_plan(path, identity)
        if eval_only:
            for variant in args.variants:
                directory = location(args, "runs", variant)
                if (not (directory / "equal_tokens.pt").is_file()
                        or not (directory / "status.json").is_file()
                        or read(directory / "status.json")["status"] != "success"):
                    raise ValueError(f"Finish training {variant} before submitting evaluation")
    elif path.exists() and args.mode not in {"check", "dry-run"}:
        raise FileExistsError("Use --resume with the same plan or a fresh --out")
    print(json.dumps({"identity": identity, "available": available,
                      "budget": asdict(budget_for(cfg.training)) if args.budget == "fixed" else CANDIDATES}, indent=2))
    if args.mode == "check":
        return
    if args.mode in {"submit", "submit-eval", "dry-run"}:
        command = slurm(args, argv, eval_only)
        print(shlex.join(command), flush=True)
        if args.mode == "dry-run":
            for v in args.variants:
                print(shlex.join(train_command(args, v, cfg.training.target_input_tokens, args.minutes * 60,
                                               profile=args.budget == "auto")))
            if args.budget == "auto":
                print("After profiling, train each variant from Base at the common budget selected in series_plan.json")
            return
        (args.out / "slurm").mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
        return
    if not os.getenv("SLURM_JOB_ID"):
        raise ValueError("Use --run/--profile/--eval inside a Slurm allocation")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active.exists():
            if read(active) != identity or not (args.resume or eval_only):
                raise ValueError("Series was started by another writer")
        else:
            write_json(active, identity)
        stop = args.out / (".stop-" + uuid4().hex)
        os.environ["FBT_STOP_FILE"] = str(stop)
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.touch())
        try:
            run_series(args, cfg, identity, available, deadline, stop)
        except Exception as exc:
            write_json(args.out / "series_status.json", {"status": "error", "reason": str(exc)})
            raise


if __name__ == "__main__":
    main()
