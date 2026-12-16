"""Resume distributed scoring by stable window ID, even with a different GPU count."""
import argparse
import math
import os
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .data import append_jsonl, write_json
from .evaluate import _read_records, load_inference_model, score_batch
from .packed import PackedCorpus, check_identity
from .pretrained import digest


def tasks(variant, dev_count, test_count, exact_count, extended):
    reference = variant == "T0"
    if not extended:
        yield "dev", "parallel_K", 1 if reference else 4, "none", dev_count
        if not reference:
            for k in (2, 8):
                yield "dev", "parallel_K", k, "none", dev_count
        yield "test", "parallel_K", 1 if reference else 8, "none", test_count
    yield "test", "exact", None, "none", min(exact_count, test_count)
    if not reference:
        for k in (2, 4):
            yield "test", "parallel_K", k, "none", min(exact_count, test_count)
        if extended:
            return
        yield "dev", "parallel_K", 1, "carry_off", min(dev_count, 128)
        if variant in ("T4", "T6"):
            yield "dev", "parallel_K", 4, "delta_off", min(dev_count, 128)


@torch.inference_mode()
def score_run(run, out, exact_count, deadline, extended=False):
    cfg = OmegaConf.load(run / "config.yaml")
    cfg.inference.checkpoint = str(run / "equal_tokens.pt")
    model, meta, device = load_inference_model(cfg)
    variant = meta["experiment"]
    world, rank = int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("RANK", 0))
    corpora = {split: PackedCorpus(cfg.data.prepared_dir, split, cfg.training.seq_len, verify=True)
               for split in ("dev", "test")}
    for corpus in corpora.values():
        check_identity(corpus.manifest, meta["identity"]["assets"])
        if digest(corpus.manifest_path) != meta["train_manifest_sha256"]:
            raise ValueError("Evaluation corpus changed since training")
    test_count = cfg.data.test_input_tokens // cfg.training.seq_len
    if not 0 < test_count <= len(corpora["test"]):
        raise ValueError("Invalid held-out test size")
    stop = os.environ.get("FBT_STOP_FILE")
    for split, method, k, intervention, count in tasks(
        variant, len(corpora["dev"]), test_count, exact_count, extended
    ):
        model.intervention = intervention
        corpus = corpora[split]
        task = out / f"{split}-{method}-{k}-{intervention}"
        task.mkdir(parents=True, exist_ok=True)
        context = {key: meta[key] for key in ("run_id", "checkpoint_id", "experiment", "input_tokens_seen",
                                              "comparison_signature", "variant_signature", "train_manifest_sha256")}
        context.update(split=split, suite="natural", mode=method, K=k, intervention=intervention,
                       dtype=cfg.inference.dtype, length=corpus.length)
        # Each fixed block has one writer. Block boundaries are stable across retries.
        block = 2 if method == "exact" else 64
        for start in range(rank * block, count, world * block):
            directory = task / str(start)
            directory.mkdir(exist_ok=True)
            file = directory / "eval_examples.jsonl"
            done = set()
            for row in _read_records(file):
                if not all(row.get(key) == value for key, value in context.items()):
                    raise ValueError(f"Incompatible evaluation records at {file}")
                done.add(row["sample_id"])
            indices = [i for i in range(start, min(start + block, count)) if corpus.metadata[i]["sample_id"] not in done]
            for offset in range(0, len(indices), cfg.inference.batch_size):
                if time.time() >= deadline or (stop and Path(stop).exists()):
                    return False
                selected = indices[offset:offset + cfg.inference.batch_size]
                x, labels, mask, rows = corpus.batch(selected, device)
                nll, _ = score_batch(model, x, labels, 0, corpus.length,
                                     "parallel" if k else "exact", k or 1, 0)
                sums = (nll * mask).sum(dim=1, dtype=torch.float64).tolist()
                if not all(map(math.isfinite, sums)):
                    raise FloatingPointError(f"Nonfinite NLL in {task}")
                for row, value in zip(rows, sums):
                    append_jsonl(file, {**context, "sample_id": row["sample_id"], "nll_sum": value,
                                        "n_targets": corpus.length, "source": row["source"]})
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--exact", type=int, required=True)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    finished = score_run(args.run, args.out, args.exact, args.deadline, args.extended)
    write_json(args.out / f"rank-{os.environ.get('RANK', 0)}.json", {"status": "success" if finished else "pending"})


if __name__ == "__main__":
    main()
