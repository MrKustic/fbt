"""Deterministic document-aware preparation and memory-mapped global order."""

import hashlib
import json
import logging
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .pretrained import asset_manifest, digest
from .synthetic import TASKS, build_example

MIX = ["fineweb_edu"] * 8 + ["pg19", "synthetic"]
SPLITS = ("dev", "test")
LOGGER = logging.getLogger(__name__)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def append_jsonl(path, row):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False, default=str) + "\n")


def global_order(count, seed):
    if count % len(MIX):
        raise ValueError("Train sequence count must be a multiple of ten")
    rng = random.Random(seed)
    result = []
    for _ in range(count // len(MIX)):
        block = MIX.copy()
        rng.shuffle(block)
        result.extend(block)
    return result


def rank_ids(step, global_batch, micro_batch, world, rank):
    if global_batch % (micro_batch * world):
        raise ValueError("Global batch must be divisible by world size × per-rank microbatch")
    start = step * global_batch
    return [
        list(range(offset + rank * micro_batch, offset + (rank + 1) * micro_batch))
        for offset in range(start, start + global_batch, world * micro_batch)
    ]


def _files(path, suffixes):
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(file for file in path.rglob("*") if file.suffix in suffixes)


def _records(path):
    files = _files(path, {".jsonl", ".parquet", ".arrow"})
    if not files:
        raise ValueError(f"No supported document shards in {path}")
    for file in files:
        if file.suffix == ".jsonl":
            with file.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    yield row.get("id") or row.get("url"), row["text"]
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq

            if file.suffix == ".parquet":
                parquet = pq.ParquetFile(file)
                columns = [k for k in ("id", "url", "text") if k in parquet.schema.names]
                for batch in parquet.iter_batches(columns=columns, batch_size=256):
                    for row in batch.to_pylist():
                        yield row.get("id") or row.get("url"), row["text"]
            else:
                with pa.memory_map(str(file), "r") as stream:
                    try:
                        reader = pa.ipc.open_stream(stream)
                        batches = iter(reader)
                    except pa.ArrowInvalid:
                        stream.seek(0)
                        reader = pa.ipc.open_file(stream)
                        batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
                    for batch in batches:
                        for row in batch.select([name for name in ("id", "url", "text")
                                                 if name in batch.schema.names]).to_pylist():
                            yield row.get("id") or row.get("url"), row["text"]


def _natural_documents(cfg, source):
    if source == "fineweb_edu":
        for doc_id, text in _records(cfg.fineweb):
            yield None, doc_id, text
    else:
        for directory, split in (("train", "train"), ("validation", "dev"), ("test", "test")):
            root = Path(cfg.pg19) / directory
            books = _files(root, {".txt"})
            records = ((file.stem, file.read_text(encoding="utf-8")) for file in books) if books else _records(root)
            for doc_id, text in records:
                yield split, doc_id, text


def _make_shard(root, name, length, size):
    ids_file = root / f"{name}.npy"
    tokens = np.lib.format.open_memmap(ids_file, mode="w+", dtype=np.uint16, shape=(size, length + 1))
    return ids_file, tokens, [None] * size


def _put(shard, index, ids, meta):
    ids_file, tokens, metadata = shard
    tokens[index] = ids
    metadata[index] = {"sample_id": f"{ids_file.stem}/{index:06d}", **meta}


def _finish(shard):
    ids_file, tokens, metadata = shard
    if any(row is None for row in metadata):
        raise RuntimeError(f"Incomplete shard {ids_file.name}")
    tokens.flush()
    info_file = ids_file.with_suffix(".jsonl")
    with info_file.open("w") as stream:
        for row in metadata:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"tokens": ids_file.name, "metadata": info_file.name, "n": len(metadata),
            "length": tokens.shape[1] - 1,
            "sha256": {"tokens": digest(ids_file), "metadata": digest(info_file)}}


def _fill_natural(config, source, tokenizer, targets, seen):
    rng = random.Random(config.data.seed + (source == "pg19"))
    if config.data.tiny:
        for split, jobs in targets.items():
            for shard, i in jobs:
                size = shard[1].shape[1]
                _put(shard, i, [rng.randrange(2, 90) for _ in range(size)],
                     {"source": source, "doc_id": f"{source}/{split}/{i}/{size}", "offset": 0})
        return

    # Start with longest held-out rows so rare eligible documents fill those first.
    remaining = {split: sorted(rows, key=lambda row: row[0][1].shape[1])
                 for split, rows in targets.items()}
    rng.shuffle(remaining["train"])
    for scanned, (official_split, doc_id, text) in enumerate(_natural_documents(config.data, source), start=1):
        if scanned % 50000 == 0:
            LOGGER.info("%s: scanned %s documents, %s windows left",
                        source, scanned, {split: len(rows) for split, rows in remaining.items()})
        if not text:
            continue
        doc_hash = hashlib.sha256(text.strip().encode()).hexdigest()
        if doc_hash in seen:
            continue
        seen.add(doc_hash)
        split_bucket = int(doc_hash[:8], 16) % 100
        split = official_split or ("dev" if split_bucket < 5 else "test" if split_bucket < 10 else "train")
        jobs = remaining[split]
        if not jobs:
            continue
        size = min(job[0][1].shape[1] for job in jobs) if split != "train" else jobs[-1][0][1].shape[1]
        if len(text) < size:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if split == "train":
            offsets = list(range(0, len(ids) - size + 1, size))
            rng.shuffle(offsets)
            for offset in offsets[:len(jobs)]:
                shard, i = jobs.pop()
                _put(shard, i, ids[offset:offset + size], {
                    "source": source, "doc_id": doc_id or doc_hash, "doc_sha256": doc_hash, "offset": offset,
                })
        else:
            # Official PG-19 validation has only 50 books. A book can supply one
            # example at each eligible length within its own official split.
            used_sizes = set()
            for j in range(len(jobs) - 1, -1, -1):
                shard, i = jobs[j]
                size = shard[1].shape[1]
                if size in used_sizes or len(ids) < size:
                    continue
                offset = rng.randrange(len(ids) - size + 1)
                _put(shard, i, ids[offset:offset + size], {
                    "source": source, "doc_id": doc_id or doc_hash, "doc_sha256": doc_hash, "offset": offset,
                })
                del jobs[j]
                used_sizes.add(size)
                if source != "pg19":
                    break
        if not any(remaining.values()):
            LOGGER.info("%s: filled all quotas after scanning %s documents", source, scanned)
            return
    missing = {split: len(jobs) for split, jobs in remaining.items() if jobs}
    if missing:
        raise ValueError(f"Insufficient eligible documents/windows for {source}: {missing}")


def prepare_data(config, output=None):
    cfg = config.data
    root = Path(output or cfg.prepared_dir)
    if root.exists():
        raise FileExistsError(f"Use a new prepared data directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = None
    assets = {"revision": "tiny-test-data"}
    if not cfg.tiny:
        from transformers import AutoTokenizer

        if not all((cfg.fineweb, cfg.fineweb_revision, cfg.pg19, cfg.pg19_revision)):
            raise ValueError("Provide local FineWeb/PG-19 paths and source revisions")
        assets = asset_manifest(config.model.local_model_path)
        tokenizer = AutoTokenizer.from_pretrained(config.model.local_model_path, local_files_only=True)
        if not tokenizer.is_fast or len(tokenizer) > 65536:
            raise ValueError("Preparation requires a fast tokenizer and a uint16 vocabulary")
    order = global_order(cfg.train_sequences, cfg.seed)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        train = _make_shard(stage, "train", config.training.seq_len, len(order))
        tasks = {src: {"train": [(train, i) for i in reversed(range(len(order))) if order[i] == src]}
                 for src in MIX[:1] + ["pg19"]}
        eval_shards = {}
        for split in SPLITS:
            for length in config.inference.lengths:
                natural = _make_shard(stage, f"{split}_natural_{length}", length, cfg.natural_per_length)
                eval_shards[natural[0].stem] = natural
                for index, src in enumerate(tasks):
                    tasks[src].setdefault(split, []).extend(
                        (natural, i) for i in range(index, cfg.natural_per_length, 2)
                    )
        seen = set()
        for source, targets in tasks.items():
            _fill_natural(config, source, tokenizer, targets, seen)

        LOGGER.info("Natural windows ready; generating synthetic retrieval rows")
        rng = random.Random(cfg.seed + 11)
        synth_train = [(train, i) for i, source in enumerate(order) if source == "synthetic"]
        conditions = [(task, distance) for distance in cfg.distances for task in TASKS]
        for j, (shard, i) in enumerate(synth_train):
            task, distance = conditions[j % len(conditions)]
            ids, meta = build_example(tokenizer, config.training.seq_len, distance, task, "train",
                                      rng.getrandbits(63), cfg.tiny)
            _put(shard, i, ids, {"source": "synthetic", **meta})
        for split in SPLITS:
            cases = conditions * cfg.synthetic_per_bin
            shard = _make_shard(stage, f"{split}_synthetic_{config.training.seq_len}",
                                config.training.seq_len, len(cases))
            eval_shards[shard[0].stem] = shard
            for i, (task, distance) in enumerate(cases):
                ids, meta = build_example(tokenizer, config.training.seq_len, distance, task, split,
                                          rng.getrandbits(63), cfg.tiny)
                _put(shard, i, ids, {"source": "synthetic", **meta})
        common = {
            "seed": cfg.seed, "tokenizer_revision": assets["revision"],
            "tokenizer_sha256": assets.get("sha256", {}).get("tokenizer.json"),
            "fineweb_revision": cfg.fineweb_revision, "pg19_revision": cfg.pg19_revision,
            "fineweb_path": cfg.fineweb, "pg19_path": cfg.pg19,
            "document_split": "FineWeb stripped-text SHA-256 buckets; PG-19 official split",
            "pg19_eval_book_reuse": "one window per book and length within its official split",
            "packing": False, "special_tokens": False, "synthetic_answer_boundary": "period",
            "synthetic_distance_bins": list(cfg.distances),
        }
        write_json(stage / "train_manifest.json", {**common, "train": _finish(train),
                                                  "source_counts": {s: order.count(s) for s in sorted(set(order))}})
        eval_info = {name: _finish(shard) for name, shard in eval_shards.items()}
        for name, shard in eval_shards.items():
            eval_info[name]["source_counts"] = {
                source: sum(row["source"] == source for row in shard[2])
                for source in sorted({row["source"] for row in shard[2]})
            }
        write_json(stage / "eval_manifest.json", {**common, "sets": eval_info})
        stage.replace(root)
    LOGGER.info("Prepared corpus published at %s", root)
    return root


class Corpus:
    def __init__(self, path, split="train", suite=None, length=None):
        path = Path(path)
        self.manifest_path = path / ("train_manifest.json" if split == "train" else "eval_manifest.json")
        manifest = json.loads(self.manifest_path.read_text())
        self.tokenizer_revision = manifest["tokenizer_revision"]
        entry = manifest["train"] if split == "train" else manifest["sets"][f"{split}_{suite}_{length}"]
        self.length = entry["length"]
        self.ids = np.load(path / entry["tokens"], mmap_mode="r")
        self.metadata = [json.loads(line) for line in (path / entry["metadata"]).read_text().splitlines()]
        if self.ids.shape != (entry["n"], self.length + 1) or len(self.metadata) != entry["n"]:
            raise ValueError("Malformed prepared shard")

    def __len__(self):
        return len(self.metadata)

    def batch(self, indices, device):
        ids = torch.from_numpy(self.ids[indices].astype(np.int64)).to(device)
        meta = [self.metadata[i] for i in indices]
        mask = torch.ones(ids.size(0), self.length, dtype=torch.bool)
        for i, row in enumerate(meta):
            if row["source"] == "synthetic":
                start, end = row["answer_start"], row["answer_end"]
                if not 1 <= start < end <= self.length + 1:
                    raise ValueError("Synthetic sequence lacks valid targets")
                mask[i].fill_(False)
                mask[i, start - 1:end - 1] = True
        return ids[:, :-1], ids[:, 1:], mask.to(device), meta
