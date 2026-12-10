import json

from fbt_kv.data import prepare_data
from fbt_kv.evaluate import evaluate
from fbt_kv.report import EXPERIMENTS, _pilot_rows

from conftest import tiny_config


def test_resume_evaluation_without_recomputing_examples(tmp_path, monkeypatch):
    cfg = tiny_config("e3", data={"prepared_dir": str(tmp_path / "data")}, out=str(tmp_path / "eval"),
                      inference={"mode": "approx", "offset": 1, "limit": 4, "prompt_length": 16})
    prepare_data(cfg)
    evaluate(cfg)
    output = tmp_path / "eval" / "eval_examples.jsonl"
    rows = output.read_text().splitlines()
    assert len(rows) == 3
    assert {json.loads(row)["n_targets"] for row in rows} == {8}
    assert [json.loads(row)["sample_id"] for row in rows] == [
        "test_natural_24/000001", "test_natural_24/000002", "test_natural_24/000003",
    ]
    baseline = output.read_bytes()
    with output.open("a") as file:
        file.write('{"sample_id":')
    import fbt_kv.evaluate as module

    def unexpected(*args, **kwargs):
        raise AssertionError("A completed selection should resume from saved per-example metrics")

    monkeypatch.setattr(module, "score_batch", unexpected)
    evaluate(cfg)
    assert output.read_bytes() == baseline
    stats = json.loads((tmp_path / "eval" / "eval_status.json").read_text())
    assert stats["completed_examples"] == 3


def test_primary_report_rejects_mixed_checkpoints_in_same_experiment():
    rows = [{"experiment": exp, "checkpoint": "equal_tokens", "checkpoint_id": f"{exp}:first",
             "suite": "natural", "mode": "exact", "split": "test", "length": 2048,
             "input_tokens_seen": 1000, "sample_id": f"test_natural_2048/{i:06d}"}
            for exp in EXPERIMENTS for i in range(2)]
    assert _pilot_rows(rows)["natural"][0] == (1000, 2)
    rows.append({**rows[0], "checkpoint_id": "unrelated:step"})
    assert _pilot_rows(rows) == {}
