import json

import pytest

from fbt_kv.pilot import EXPERIMENTS, calibrate


def _profiles(tmp_path):
    files = []
    for exp in EXPERIMENTS:
        path = tmp_path / f"{exp}.json"
        data = {
            "experiment": exp, "world_size": 4 if exp == "E4" else 1, "status": "success",
            "device": "cuda:0", "seed": 42, "manifest_sha256": "a", "revision": "b",
            "batch_tokens": 32768, "available_tokens": 100_000_000, "dtype": "bf16",
            "seq_len": 2048, "global_batch_sequences": 16, "attention_backend": "flash_attn2",
            "far_backend": "far_direct", "k3_per_block": 1,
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
