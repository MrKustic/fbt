"""Audit the entire prepared corpus before any pilot allocation."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .data import MIX, SPLITS, global_order, write_json
from .pretrained import asset_manifest, digest
from .synthetic import SPLIT_POOL, TASKS


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _verified_origin(path, revision):
    root = Path(path)
    descriptor = root / "source_manifest.json"
    if not descriptor.is_file():
        return {"source_path": str(root), "revision": revision, "verified_local_assets": None}, {}
    manifest = json.loads(descriptor.read_text())
    _check(manifest["revision"] == revision, f"Source revision differs from {descriptor}")
    listings = manifest.get("official_split_lists", {})
    entries = manifest["files"] + list(listings.values())
    _check(bool(entries), f"Empty source manifest: {descriptor}")
    verified = set()
    for entry in entries:
        local = root / entry["path"]
        _check(local.is_file() and local.stat().st_size == entry["size"], f"Missing or incomplete source: {local}")
        checksum = digest(local)
        _check(checksum == entry["sha256"] == entry.get("upstream_lfs_sha256", checksum),
               f"Source checksum mismatch: {local}")
        verified.add(entry["path"])
    official = {}
    for split, entry in listings.items():
        names = set((root / entry["path"]).read_text().splitlines())
        expected = 28602 if split == "train" else 50 if split == "validation" else 100
        _check(len(names) == expected, f"Incomplete official PG-19 {split} list")
        actual = {name for name in verified if name.startswith(f"{split}/")}
        _check(actual <= names, f"Downloaded books outside official PG-19 {split} split")
        if split != "train":
            _check(actual == names, f"Missing official PG-19 {split} books")
        official["dev" if split == "validation" else split] = {Path(name).stem for name in actual}
    return {
        "source_path": str(root), "revision": revision, "repo": manifest.get("repo"),
        "source_manifest_sha256": digest(descriptor), "verified_local_assets": len(entries),
        "bytes": sum(entry["size"] for entry in entries),
        "book_counts": {split: len(books) for split, books in official.items()} if official else None,
    }, official


def _load_shard(root, name, entry, expected_size, expected_length):
    _check(entry["n"] == expected_size and entry["length"] == expected_length,
           f"Unexpected quota or length for {name}")
    _check(entry["tokens"] == f"{name}.npy" and entry["metadata"] == f"{name}.jsonl",
           f"Unexpected shard names for {name}")
    for key in ("tokens", "metadata"):
        _check(digest(root / entry[key]) == entry["sha256"][key], f"Checksum mismatch: {entry[key]}")
    ids = np.load(root / entry["tokens"], mmap_mode="r", allow_pickle=False)
    _check(ids.dtype == np.uint16 and ids.shape == (expected_size, expected_length + 1),
           f"Invalid uint16 shard shape for {name}")
    with (root / entry["metadata"]).open() as stream:
        metadata = [json.loads(line) for line in stream]
    _check(len(metadata) == expected_size, f"Incorrect metadata length for {name}")
    return ids, metadata


def _synthetic(row, ids, split, length, distances, sample_id):
    start, end = row["answer_start"], row["answer_end"]
    _check(0 < row["record_end"] < row["query_start"] < start < end == length + 1,
           f"Unaligned synthetic metadata: {sample_id}")
    distance = row["query_start"] - row["record_end"]
    _check(distance == row["distance"] == row["target_distance"] and distance in distances,
           f"Incorrect retrieval distance: {sample_id}")
    _check(row["task"] in TASKS, f"Invalid synthetic task: {sample_id}")
    answer_ids = ids[start:end].tolist()
    _check(answer_ids == row["answer_ids"], f"Token labels differ from synthetic metadata: {sample_id}")
    pool = range(SPLIT_POOL[split], SPLIT_POOL[split] + 9000)
    answer = int(row["answer"].rsplit("_", 1)[-1])
    numbers = [answer, row["record_id"], *row["distractor_ids"], *row["distractor_values"]]
    if row["old_value"] is not None:
        numbers.append(row["old_value"])
    _check(all(number in pool for number in numbers), f"Synthetic key/value split overlap: {sample_id}")
    return answer_ids


def _audit_rows(ids, metadata, *, name, split, length, expected, distances,
                official, tokenizer, doc_split, id_split, window_split):
    bins = Counter()
    sources = Counter()
    shard_documents = set()
    answer_ids, expected_answers = [], []
    supervised = 0
    for i, (row, tokens, source) in enumerate(zip(metadata, ids, expected, strict=True)):
        sample_id = f"{name}/{i:06d}"
        _check(row["sample_id"] == sample_id and row["source"] == source,
               f"Sample ID or source differs from the deterministic order: {sample_id}")
        sources[source] += 1
        checksum = hashlib.sha256(tokens).digest()
        previous = window_split.setdefault(checksum, split)
        _check(previous == split, f"Identical token window crosses {previous}/{split}: {sample_id}")
        if source == "synthetic":
            answer = _synthetic(row, tokens, split, length, distances, sample_id)
            answer_ids.append(answer)
            expected_answers.append(row["answer"] + ".")
            supervised += len(answer)
            bins[row["task"], row["distance"]] += 1
            continue
        doc = row["doc_sha256"]
        doc_id = str(row["doc_id"])
        _check(_sha256(doc) and row["offset"] >= 0 and bool(doc_id), f"Invalid natural metadata: {sample_id}")
        _check(doc_split.setdefault(doc, split) == split, f"Document SHA-256 crosses splits: {sample_id}")
        _check(id_split.setdefault((source, doc_id), split) == split, f"Document ID crosses splits: {sample_id}")
        if source == "fineweb_edu":
            bucket = int(doc[:8], 16) % 100
            assigned = "dev" if bucket < 5 else "test" if bucket < 10 else "train"
            _check(assigned == split, f"FineWeb document assigned to the wrong split: {sample_id}")
        elif source == "pg19" and official:
            _check(doc_id in official[split], f"PG-19 book outside its official split: {sample_id}")
        if split != "train":
            _check(doc not in shard_documents, f"Repeated natural document at the same eval length: {sample_id}")
        shard_documents.add(doc)
        supervised += length
    actual_answers = [value.strip() for value in tokenizer.batch_decode(answer_ids)] if answer_ids else []
    _check(actual_answers == expected_answers, f"Synthetic answers do not decode to their expected text: {name}")
    return {
        "source_counts": dict(sources), "natural_documents": len(shard_documents),
        "supervised_targets": supervised, "synthetic_bins": {f"{task}/{d}": n for (task, d), n in sorted(bins.items())},
    }


def verify_data(config):
    root = Path(config.data.prepared_dir)
    model = Path(config.model.local_model_path)
    manifests = {name: json.loads((root / f"{name}_manifest.json").read_text()) for name in ("train", "eval")}
    train, evaluate = manifests["train"], manifests["eval"]
    shared = ("seed", "tokenizer_revision", "tokenizer_sha256", "fineweb_revision", "pg19_revision",
              "fineweb_path", "pg19_path", "document_split", "pg19_eval_book_reuse", "packing",
              "special_tokens", "synthetic_answer_boundary", "synthetic_distance_bins")
    _check(all(train[key] == evaluate[key] for key in shared), "Training and eval provenance differs")
    _check(not train["packing"] and not train["special_tokens"] and train["synthetic_answer_boundary"] == "period",
           "Unexpected packing or token boundary policy")
    assets = asset_manifest(model)
    _check(train["tokenizer_revision"] == assets["revision"] and
           train["tokenizer_sha256"] == assets["sha256"]["tokenizer.json"] == digest(model / "tokenizer.json"),
           "Tokenizer checksum or revision differs from the pinned SmolLM2 asset")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    vocab = len(tokenizer)
    sources = {}
    sources["fineweb_edu"], _ = _verified_origin(train["fineweb_path"], train["fineweb_revision"])
    sources["pg19"], official = _verified_origin(train["pg19_path"], train["pg19_revision"])

    n = config.data.train_sequences
    length = config.training.seq_len
    distances = list(config.data.distances)
    train_order = global_order(n, config.data.seed)
    _check(config.data.seed == train["seed"] and distances == train["synthetic_distance_bins"],
           "Seed or synthetic distances differ from the requested pilot")
    natural = config.data.natural_per_length
    _check(natural >= 2 and natural % 2 == 0, "Expected source-balanced natural evaluation")
    synth_order = [(task, distance) for distance in distances for task in TASKS] * config.data.synthetic_per_bin
    expected_sets = {"train": (train["train"], "train", length, train_order)}
    for split in SPLITS:
        for t in config.inference.lengths:
            name = f"{split}_natural_{t}"
            expected_sets[name] = (evaluate["sets"][name], split, t, ["fineweb_edu", "pg19"] * (natural // 2))
        name = f"{split}_synthetic_{length}"
        expected_sets[name] = (evaluate["sets"][name], split, length, ["synthetic"] * len(synth_order))
    _check(set(evaluate["sets"]) == expected_sets.keys() - {"train"}, "Unexpected evaluation shard list")

    doc_split, id_split, window_split = {}, {}, {}
    sets = {}
    for name, (entry, split, size, order) in expected_sets.items():
        ids, meta = _load_shard(root, name, entry, len(order), size)
        _check(int(ids.max()) < vocab, f"Out-of-vocabulary token ID in {name}")
        counts = _audit_rows(ids, meta, name=name, split=split, length=size, expected=order,
                             distances=distances, official=official, tokenizer=tokenizer,
                             doc_split=doc_split, id_split=id_split, window_split=window_split)
        quota = train["source_counts"] if split == "train" else entry["source_counts"]
        _check(counts["source_counts"] == quota, f"Wrong source counts for {name}")
        if "_synthetic_" in name:
            _check([(row["task"], row["distance"]) for row in meta] == synth_order,
                   f"Unbalanced or reordered synthetic conditions: {name}")
        if name == "train":
            conditions = [(task, distance) for distance in distances for task in TASKS]
            actual = [(row["task"], row["distance"]) for row in meta if row["source"] == "synthetic"]
            _check(all(case == conditions[i % len(conditions)] for i, case in enumerate(actual)),
                   "Training synthetic conditions differ from their deterministic cycle")
        sets[name] = {"sequences": len(order), "input_tokens": len(order) * size,
                      "length": size, "max_token_id": int(ids.max()), **counts}

    cap = config.training.target_max_input_tokens
    _check(n * length >= cap, f"Corpus is below the requested train cap of {cap} input tokens")
    batch = config.training.global_batch_sequences
    max_steps = min(n // batch, cap // (batch * length))
    report = {
        "status": "verified", "manifests_sha256": {name: digest(root / f"{name}_manifest.json")
                                                 for name in manifests},
        "tokenizer_revision": assets["revision"], "tokenizer_sha256": train["tokenizer_sha256"],
        "sources": sources, "sets": sets, "source_mix_per_10": dict(Counter(MIX)),
        "natural_document_sha256_count_by_split": dict(Counter(doc_split.values())),
        "pilot": {"target_input_tokens_cap": cap, "global_batch_sequences": batch,
                  "input_tokens_per_step": batch * length, "max_whole_batch_steps": max_steps,
                  "max_whole_batch_input_tokens": max_steps * batch * length},
    }
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "corpus_verification.json", report)
    return report
