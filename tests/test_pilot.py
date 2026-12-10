import json
from types import SimpleNamespace

import pytest

from fbt_kv.pilot import EXPERIMENTS, STAGE_HOURS, _eval_checkpoints, _eval_phase, _keep_resume_target, calibrate, slurm_command


def _profiles(tmp_path):
    files = []
    for exp in EXPERIMENTS:
        path = tmp_path / f"{exp}.json"
        data = {
            "experiment": exp, "world_size": 4 if exp == "E4" else 1, "status": "success",
            "manifest_sha256": "a", "revision": "b",
            "batch_tokens": 32768, "available_tokens": 100_000_000,
            "runtime": {"gpu": "NVIDIA A100-SXM4-80GB", "gpu_memory_bytes": 85_899_345_920},
            "protocol": {"training": {"warmup_fraction": .02, "fixed_k": None, "k3_per_block": 1,
                                      "target_max_input_tokens": 100_000_000}},
            "step_seconds_by_k": {"1": 10} if exp in {"E0", "E1"} else
            {"2": 18, "3": 28} if exp != "E4" else {"2": 5, "3": 7},
        }
        path.write_text(json.dumps(data))
        files.append(path)
    return files


def test_pilot_calibration_uses_weighted_times(tmp_path):
    paths = _profiles(tmp_path)
    plan = calibrate(paths)
    ddp_limit = int(.85 * 10800 / 5.2) * 32768
    assert plan["target_input_tokens"] == ddp_limit
    assert plan["throughput_tokens_per_second"]["E3"] == pytest.approx(32768 / 19)
    assert plan["warmup_steps"] == 36


def test_pilot_rejects_mismatched_corpus(tmp_path):
    paths = _profiles(tmp_path)
    data = json.loads(paths[-1].read_text())
    data["manifest_sha256"] = "different"
    paths[-1].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="must match"):
        calibrate(paths)


def test_console_entry_can_load_packaged_hydra_configs():
    import subprocess
    import sys

    invocation = [sys.executable, "-c", "from fbt_kv.cli import main; main()", "--cfg", "job", "experiment=e3"]
    result = subprocess.run(invocation, check=True, capture_output=True, text=True)
    assert "id: E3" in result.stdout
    assert "feedback: far" in result.stdout



def test_pilot_rejects_mismatched_training_settings(tmp_path):
    paths = _profiles(tmp_path)
    data = json.loads(paths[-1].read_text())
    data["protocol"]["training"]["k3_per_block"] = 2
    paths[-1].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="training protocol"):
        calibrate(paths)


def test_pilot_requires_measured_slowest_k(tmp_path):
    paths = _profiles(tmp_path)
    data = json.loads(paths[-1].read_text())
    del data["step_seconds_by_k"]["3"]
    paths[-1].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="K=3"):
        calibrate(paths)



def test_parallel_slurm_steps_request_partitioned_host_memory(monkeypatch):
    monkeypatch.setenv("FBT_STEP_MEMORY_GIB", "12")
    solo = slurm_command(1, 6, "train", [])
    ddp = slurm_command(4, 24, "train", [], distributed=True)
    assert "--mem=12G" in solo and "--gres=gpu:1" in solo
    assert "--mem=48G" in ddp and "--nproc_per_node=4" in ddp

def test_15_hour_pilot_reserves_time_for_evaluation_and_recalibrates(tmp_path):
    preflight, single, ddp, evaluation = STAGE_HOURS[15]
    assert (preflight, single, ddp, evaluation) == (2, 8, 2, 3)
    assert sum(STAGE_HOURS[15]) == 15
    files = _profiles(tmp_path)
    plan = calibrate(files, seconds_single=single * 3600, seconds_ddp=ddp * 3600)
    assert plan["seconds_single_gpu"] == 28800
    assert plan["seconds_E4"] == 7200
    assert plan["target_input_tokens"] < calibrate(files)["target_input_tokens"]

def test_resume_preserves_original_token_schedule(tmp_path):
    profiles = _profiles(tmp_path)
    previous = calibrate(profiles, seconds_single=28800, seconds_ddp=7200)
    faster_slot = calibrate(profiles)
    resumed = _keep_resume_target(faster_slot, previous)
    assert resumed["target_input_tokens"] == previous["target_input_tokens"]
    assert resumed["optimizer_steps"] == previous["optimizer_steps"]
    assert resumed["warmup_steps"] == previous["warmup_steps"]
    with pytest.raises(ValueError, match="resuming requires"):
        _keep_resume_target(previous, faster_slot)


def test_eval_resolves_the_common_pt_checkpoint_and_its_equal_tokens_alias(tmp_path):
    for exp in EXPERIMENTS:
        folder = tmp_path / exp
        folder.mkdir()
        (folder / "step_2.pt").touch()
        checkpoint = folder / "step_10.pt"
        checkpoint.touch()
        if exp == "E0":
            (folder / "step_11.pt").touch()
        if exp != "E4":
            (folder / "equal_tokens.pt").hardlink_to(checkpoint)
    selected = _eval_checkpoints(tmp_path, dry_run=False)
    assert selected["E4"] == tmp_path / "E4" / "step_10.pt"
    assert all(selected[exp] == tmp_path / exp / "equal_tokens.pt" for exp in EXPERIMENTS[:-1])


def test_exact_only_evaluation_uses_the_two_full_test_sets(tmp_path):
    args = SimpleNamespace(dry_run=True, exact_only=True, cpus_per_gpu=6, overrides=[])
    commands = []
    _eval_phase(args, tmp_path, 0, lambda batch, deadline: commands.extend(cmd for cmd, _ in batch))
    assert len(commands) == 10
    for cmd in commands:
        assert {"action=evaluate", "inference.mode=exact", "inference.split=test",
                "inference.length=2048", "inference.limit=64"} <= set(cmd)
    assert sum("inference.greedy_limit=64" in cmd for cmd in commands) == 5
