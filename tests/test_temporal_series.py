import json
import shlex
import time
from pathlib import Path

import pytest

from fbt_kv import temporal_series as series
from fbt_kv.budget import budget_for
from fbt_kv.data import write_json
from fbt_kv.temporal_report import paired
from test_temporal import config


def test_forecast_and_fixed_budget():
    cfg = config().training
    speeds = {v: 100000 if v == "t0" else 35000 for v in series.VARIANTS}
    estimate = series.forecast(budget_for(cfg), speeds, 72000)
    assert estimate["total_update_seconds"] / 3600 == pytest.approx(8.63, abs=.01)
    assert estimate["estimated_total_seconds"] / 3600 == pytest.approx(11.15, abs=.02)
    assert series.select_budget(cfg, 999817216, speeds, 72000)[0].requested == 250000000
    assert series.select_budget(cfg, 999817216, speeds, 4000)[0] is None
    assert series.select_budget(cfg, 100000000, speeds, 72000)[0].requested == 100000000
    assert cfg.target_input_tokens == 250000000


def test_slurm_geometry_and_dry_run(tmp_path, monkeypatch, capsys):
    argv = ["--dry-run", "--variants", "t0,t1,t2,t4,t6", "--budget", "auto", "--out", str(tmp_path / "out")]
    cfg = config()
    monkeypatch.setattr(series, "preflight", lambda _: (cfg, {}, 999817216))
    monkeypatch.setattr(series.subprocess, "run", lambda *a, **k: pytest.fail("dry-run invoked a subprocess"))
    series.main(argv)
    lines = capsys.readouterr().out.splitlines()
    submissions = [shlex.split(line) for line in lines if line.startswith("sbatch ")]
    assert len(submissions) == 1
    assert {"--nodes=1", "--ntasks=1", "--gres=gpu:4", "--cpus-per-task=24", "--mem=96G"} <= set(submissions[0])
    assert "--run" in submissions[0][-1] and "--dry-run" not in submissions[0][-1]
    commands = [line for line in lines if line.startswith("srun ")]
    assert len(commands) == 5
    assert all("--ntasks=1" in line and "--nproc-per-node=4" in line for line in commands)
    assert not (tmp_path / "out").exists()
    for gpus in (1, 2):
        args = series.args_for(["--run", "--variants", "t4", "--gpus", str(gpus), "--out", str(tmp_path)])
        assert f"--nproc-per-node={gpus}" in series.torchrun(args)


def test_partial_does_not_advance(tmp_path, monkeypatch):
    cfg = config()
    args = series.args_for(["--run", "--out", str(tmp_path)])
    calls = []
    def launch(command, check):
        calls.append(command)
        directory = Path(next(s[4:] for s in command if s.startswith("out=")))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "resume.pt").touch()
        write_json(directory / "status.json", {"status": "partial"})
    monkeypatch.setattr(series.subprocess, "run", launch)
    inputs = (cfg, {"gpus": 4}, 999817216, time.time() + 72000, tmp_path / "stop")
    series.run_series(args, *inputs)
    path = tmp_path / "series_plan.json"
    initial = path.read_bytes()
    assert len(calls) == 1 and "experiment=t0" in calls[0]
    assert json.loads(initial)["budget"]["requested"] == 250000000
    assert series.read(tmp_path / "series_status.json")["status"] == "partial"
    args.resume = True
    series.run_series(args, *inputs)
    assert len(calls) == 2 and any(s.startswith("training.resume=") for s in calls[-1])
    assert path.read_bytes() == initial
    with pytest.raises(ValueError, match="gpus"):
        series.checked_plan(path, {"gpus": 2})


def test_paired_blocks_and_exact():
    samples = {"T4": {str(i): (1., 2) for i in range(768)}, "T1": {str(i): (2., 2) for i in range(768)}}
    diff = paired(samples, {"T4": 1, "T1": -1}, bootstrap=True)
    assert diff["ci_low"] == diff["ci_high"] == diff["delta_nll"] == -.5
    assert paired(samples, {"T4": 1, "T1": -1})["ci_low"] is None


def test_eval_submission_keeps_training_plan(tmp_path, monkeypatch):
    cfg = config()
    identity = {"variants": ["t4"], "seed": 77, "micro": 2, "budget_mode": "fixed",
                "requested": 200000000, "gpus": 4}
    plan = {"identity": identity}
    write_json(tmp_path / "series_plan.json", {**plan, "plan_sha256": series.signature(plan)})
    def check(args):
        assert (args.gpus, args.seed, args.micro, args.tokens) == (4, 77, 2, 200000000)
        return cfg, identity, 999817216
    monkeypatch.setattr(series, "preflight", check)
    commands = []
    monkeypatch.setattr(series.subprocess, "run", lambda command, **kwargs: commands.append(command))
    argv = ["--submit-eval", "--gpus", "2", "--minutes", "120", "--out", str(tmp_path)]
    with pytest.raises(ValueError, match="Finish training"):
        series.main(argv)
    assert commands == []
    run = tmp_path / "runs/T4/seed77"
    run.mkdir(parents=True)
    (run / "equal_tokens.pt").touch()
    write_json(run / "status.json", {"status": "success"})
    series.main(argv)
    assert len(commands) == 1 and "--gres=gpu:2" in commands[0] and "--time=120" in commands[0]
    worker = shlex.split(commands[0][-1].removeprefix("--wrap="))
    assert "--eval" in worker and "--run" not in worker and "--submit-eval" not in worker
