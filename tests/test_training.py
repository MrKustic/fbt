import json

import torch

from fbt_kv.data import Corpus, global_order, prepare_data, rank_ids
from fbt_kv.model import sequence_loss, token_nll
from fbt_kv.train import k_for_step, optimizer_for, train

from conftest import tiny_config


def test_loss_is_next_token_and_sequence_normalized():
    logits = torch.tensor([[[2., 1.], [3., 1.]], [[0., 0.], [-1., 1.]]])
    labels = torch.tensor([[0, 1], [1, 1]])
    mask = torch.tensor([[True, True], [False, True]])
    logp = logits.log_softmax(dim=-1)
    manual = ((-logp[0, 0, 0] - logp[0, 1, 1]) / 2 - logp[1, 1, 1]) / 2
    torch.testing.assert_close(sequence_loss(token_nll(logits, labels), mask), manual)


def test_data_order_splits_and_alignment(tmp_path):
    cfg = tiny_config()
    a = prepare_data(cfg, tmp_path / "a")
    b = prepare_data(cfg, tmp_path / "b")
    for file in sorted(a.iterdir()):
        assert file.read_bytes() == (b / file.name).read_bytes()
    for step in (0, 13):
        for world in (1, 2, 4):
            batches = [rank_ids(step, 16, 2, world, rank) for rank in range(world)]
            all_indices = [i for micro in zip(*batches) for rank in micro for i in rank]
            assert all_indices == list(range(step * 16, (step + 1) * 16))
    assert len(set(global_order(100, 1463))) == 3
    sets = []
    for split in ("train", "dev", "test"):
        corpus = Corpus(a, split) if split == "train" else Corpus(a, split, "synthetic", 24)
        x, y, mask, meta = corpus.batch(list(range(len(corpus))), "cpu")
        assert torch.equal(x[:, 1:], y[:, :-1])
        actual = set()
        for i, row in enumerate(meta):
            if row["source"] == "synthetic":
                assert y[i][mask[i]].tolist() == row["answer_ids"]
                assert row["query_start"] - row["record_end"] == row["target_distance"]
                actual.add(row["answer"])
        sets.append(actual)
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i))


def test_optimizer_and_accumulation(model_factory):
    base, accum = model_factory(), model_factory()
    cfg = tiny_config().training
    device = torch.device("cpu")
    full_opt, accum_opt = optimizer_for(base, cfg, device), optimizer_for(accum, cfg, device)
    assert {g["label"] for g in full_opt.param_groups} == {"backbone", "feedback"}
    assert {g["weight_decay"] for g in full_opt.param_groups} == {0, 0.1}
    x = torch.arange(32).view(4, 8)
    y = (x + 1) % 128
    mask = torch.ones_like(x, dtype=torch.bool)
    base(x, y, mask, K=2)[0].backward()
    for ids, labels, m in zip(x.split(2), y.split(2), mask.split(2)):
        (accum(ids, labels, m, K=2)[0] / 2).backward()
    for a, b in zip(base.parameters(), accum.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=1e-5)
    full_opt.step()
    accum_opt.step()
    for a, b in zip(base.parameters(), accum.parameters()):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)


def test_schedule_and_resume_match(tmp_path):
    for block in range(3):
        schedule = [k_for_step(i, 42, "far") for i in range(block * 10, (block + 1) * 10)]
        assert schedule.count(2) == 9
        assert schedule.count(3) == 1
    data = tmp_path / "data"
    full, part = tmp_path / "full", tmp_path / "part"
    cfg = tiny_config(data={"prepared_dir": str(data)})
    prepare_data(cfg)
    cfg.out = str(full)
    train(cfg)
    cfg.out = str(part)
    train(cfg, stop_after_steps=1)
    recent = json.loads((part / "metrics.jsonl").read_text())
    with (part / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps({**recent, "optimizer_step": 2, "next_sample_index": 99}) + "\n")
        stream.write('{"optimizer_step":')
    cfg.training.resume = str(part / "resume.pt")
    train(cfg)
    a, b = [torch.load(out / "equal_tokens.pt", weights_only=True) for out in (full, part)]
    for name in a["weights"]:
        torch.testing.assert_close(a["weights"][name], b["weights"][name], atol=0, rtol=0)
    history = [json.loads(line) for line in (part / "metrics.jsonl").read_text().splitlines()]
    assert [row["next_sample_index"] for row in history] == [4, 8]
    assert history[1]["input_tokens_seen"] == 192
    assert history[0]["run_id"] == history[1]["run_id"]
