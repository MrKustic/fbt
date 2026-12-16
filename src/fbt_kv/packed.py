"""Bounded-memory, SHA-split natural text streams for scratch pretraining."""

import hashlib
import json
import random
import shutil
import sqlite3
import tempfile
from bisect import bisect_right
from collections.abc import Sequence
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .budget import budget_for
from .data import LOGGER, _files, _records, write_json
from .pretrained import digest
from .scratch_assets import tokenizer_at, verify_assets

FORMAT = "fbt-packed-stream-v1"
MANIFEST = "packed_manifest.json"
SOURCE = "fineweb_edu"


def document_split(checksum):
    bucket = int(checksum[:8], 16) % 100
    return "dev" if bucket < 5 else "test" if bucket < 10 else "train"


class StreamWriter:
    def __init__(self, path, split, limit, vocab_size, documents_file):
        self.path = path
        self.split = split
        self.limit = limit
        self.vocab_size = vocab_size
        self.buffer = np.empty(limit, dtype="<u2")
        self.used = self.total = self.documents = 0
        self.shards = []
        self.doc_hash = hashlib.sha256()
        self.documents_file = documents_file

    def append_document(self, ids, checksum, eos):
        self.append(ids)
        self.append([eos])
        self.documents += 1
        value = bytes.fromhex(checksum)
        self.doc_hash.update(value)
        self.documents_file.write(value)

    def append(self, ids):
        values = np.asarray(ids, dtype=np.int64)
        if values.size and (values.min() < 0 or values.max() >= min(65536, self.vocab_size)):
            raise ValueError(f"Tokenizer output out of bounds in {self.split}")
        offset = 0
        while offset < len(values):
            count = min(self.limit - self.used, len(values) - offset)
            self.buffer[self.used:self.used + count] = values[offset:offset + count]
            self.used += count
            offset += count
            if self.used == self.limit:
                self.flush()

    @property
    def positions(self):
        return max(0, self.total + self.used - 1)

    def flush(self):
        if not self.used:
            return
        path = self.path / f"{self.split}-{len(self.shards):06d}.u16"
        with path.open("wb") as stream:
            stream.write(memoryview(self.buffer[:self.used]).cast("B"))
        self.shards.append({"file": path.name, "offset": self.total, "ids": self.used, "sha256": digest(path)})
        self.total += self.used
        self.used = 0

    def finish(self, length):
        self.flush()
        self.documents_file.flush()
        positions = self.positions
        tail = positions % length
        return {"documents": self.documents, "ordered_document_hashes_sha256": self.doc_hash.hexdigest(),
                "document_hashes_file": Path(self.documents_file.name).name,
                "ids": self.total, "stream_positions": positions, "input_tokens": positions - tail,
                "target_tokens": positions - tail, "tail_positions": tail, "shards": self.shards}


def _targets(config):
    length = config.training.seq_len
    targets = {"train": budget_for(config.training).effective}
    for split in ("dev", "test"):
        requested = config.data[f"{split}_input_tokens"]
        if type(requested) is not int or requested < 0 or (split == "dev" and not requested):
            raise ValueError("Set positive dev and nonnegative test input token counts")
        if requested:
            targets[split] = ((requested + length - 1) // length) * length
    return targets


def _tokenize(config, paths, writers, targets, tokenizer, db, eos):
    batch = []
    scanned = duplicates = 0

    def flush_batch():
        selected = [(split, text, checksum) for split, text, checksum in batch
                    if writers[split].positions < targets[split]]
        encodings = tokenizer([text for _, text, _ in selected], add_special_tokens=False,
                              truncation=False, verbose=False)["input_ids"] if selected else []
        for (split, _, checksum), ids in zip(selected, encodings):
            if writers[split].positions < targets[split]:
                writers[split].append_document(ids, checksum, eos)
        batch.clear()

    for path in paths:
        for _, text in _records(path):
            scanned += 1
            text = text.strip() if text else ""
            if text:
                checksum = hashlib.sha256(text.encode()).hexdigest()
                split = document_split(checksum)
                if split in writers and writers[split].positions < targets[split]:
                    inserted = db.execute("INSERT OR IGNORE INTO documents VALUES (?)", (bytes.fromhex(checksum),))
                    if inserted.rowcount:
                        batch.append((split, text, checksum))
                    else:
                        duplicates += 1
            if len(batch) == config.data.tokenizer_batch_documents:
                flush_batch()
            if scanned % 50000 == 0:
                db.commit()
                LOGGER.info("Scanned %s documents, current positions %s", scanned,
                            {split: writer.positions for split, writer in writers.items()})
            if all(writers[split].positions >= target for split, target in targets.items()):
                return scanned, duplicates
        flush_batch()
        if all(writers[split].positions >= target for split, target in targets.items()):
            break
    return scanned, duplicates


def _excluded_corpus(config, assets):
    root = Path(config.data.exclude_train_dir)
    path = root / MANIFEST
    manifest = _manifest(path)
    check_identity(manifest, assets)
    if (manifest["length"] != config.training.seq_len or manifest["seed"] != config.data.seed
            or manifest["fineweb_revision"] != config.data.fineweb_revision):
        raise ValueError("Parent corpus length, seed or FineWeb revision differs")
    _verify_document_split(root, "train", manifest["sets"]["train"])
    return manifest, digest(path)


def _exclude_documents(db, path):
    with path.open("rb") as stream:
        while raw := stream.read(32 * 65536):
            db.executemany("INSERT INTO documents VALUES (?)",
                           ((raw[i:i + 32],) for i in range(0, len(raw), 32)))
    db.commit()


def prepare_packed(config):
    cfg = config.data
    assets = verify_assets(config.assets)
    targets = _targets(config)
    root = Path(cfg.prepared_dir)
    if root.exists():
        manifest = verify_packed(config, assets)
        if cfg.fineweb and str(Path(cfg.fineweb).resolve()) != manifest["fineweb_path"]:
            raise ValueError(f"Existing corpus uses a different FineWeb-Edu source at {root}")
        return root
    if not cfg.fineweb or not cfg.fineweb_revision:
        raise ValueError("Supply data.fineweb and data.fineweb_revision for local FineWeb-Edu shards")
    if min(cfg.shard_ids, cfg.tokenizer_batch_documents) < 1:
        raise ValueError("Shard size and tokenizer batch size must be positive")
    paths = _files(cfg.fineweb, {".jsonl", ".parquet", ".arrow"})
    if not paths:
        raise ValueError(f"No FineWeb-Edu document shards found at {cfg.fineweb}")
    random.Random(cfg.seed).shuffle(paths)
    parent_hash = None
    held_out = {}
    if cfg.exclude_train_dir:
        parent, parent_hash = _excluded_corpus(config, assets)
        parent_root = Path(cfg.exclude_train_dir)
        for split, target in targets.items():
            if split == "train":
                continue
            entry = parent["sets"].get(split)
            if not entry or entry["input_tokens"] < target:
                raise ValueError(f"Parent corpus lacks sufficient {split} data")
            held_out[split] = entry
    tokenizer = tokenizer_at(config.assets.path)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fbt-packed-", dir=root.parent) as temp:
        stage = Path(temp) / "corpus"
        stage.mkdir()
        for split, entry in held_out.items():
            _verify_document_split(parent_root, split, entry)
            shutil.copyfile(parent_root / entry["document_hashes_file"], stage / entry["document_hashes_file"])
            for path, _, count, checksum in _checked_shards(parent_root, entry, config.training.seq_len):
                _verify_shard(path, count, checksum, assets["architecture"]["vocab_size"])
                shutil.copyfile(path, stage / path.name)
        to_pack = {split: target for split, target in targets.items() if split not in held_out}
        vocab_size = assets["architecture"]["vocab_size"]
        with ExitStack() as stack:
            writers = {split: StreamWriter(stage, split, cfg.shard_ids, vocab_size,
                                           stack.enter_context((stage / f"{split}-documents.sha256").open("wb")))
                       for split in to_pack}
            dedup = stack.enter_context(closing(sqlite3.connect(Path(temp) / "documents.sqlite3")))
            dedup.execute("CREATE TABLE documents (hash BLOB PRIMARY KEY) WITHOUT ROWID")
            if parent_hash:
                _exclude_documents(dedup, parent_root / parent["sets"]["train"]["document_hashes_file"])
            scanned, duplicates = _tokenize(config, paths, writers, to_pack, tokenizer, dedup, assets["eos_token_id"])
            length = config.training.seq_len
            entries = {split: writer.finish(length) for split, writer in writers.items()}
            entries.update(held_out)
        for split, target in targets.items():
            actual = entries[split]["input_tokens"]
            if actual < target:
                raise ValueError(f"Insufficient {split} corpus: {actual:,} available input tokens; {target:,} required")
        manifest = {"format": FORMAT, "length": length, "seed": cfg.seed, "source": SOURCE,
                    "fineweb_revision": cfg.fineweb_revision, "fineweb_path": str(Path(cfg.fineweb).resolve()),
                    "source_shards": [{"path": str(p.resolve()), "bytes": p.stat().st_size} for p in paths],
                    "source_order": "sorted paths shuffled with Python Random(seed), then on-disk row order",
                    "document_split": "strip + UTF-8 SHA-256; first eight hex digits % 100; dev <5/test <10/train rest",
                    "deduplication": "SQLite exact normalized-text SHA-256 before packing",
                    "packing": "stream with EOS after each document; T+1 IDs per window with stride T",
                    "tokenizer_revision": assets["revision"], "tokenizer_sha256": assets["tokenizer_sha256"],
                    "eos_token_id": assets["eos_token_id"], "vocab_size": vocab_size, "dtype": "<u2",
                    "preparation_budget": asdict(budget_for(config.training)), "requested_split_positions": targets,
                    "scanned_documents": scanned, "skipped_duplicates": duplicates, "sets": entries}
        if parent_hash:
            manifest["excluded_train_manifest_sha256"] = parent_hash
        write_json(stage / MANIFEST, manifest)
        stage.rename(root)
    return root


def _manifest(path):
    result = json.loads(path.read_text())
    if result.get("format") != FORMAT or result.get("dtype") != "<u2":
        raise ValueError(f"Unsupported scratch corpus format: {path}")
    return result


def _checked_shards(root, entry, length):
    offset = 0
    for shard in entry["shards"]:
        name = shard["file"]
        if Path(name).name != name or shard["offset"] != offset or shard["ids"] < 1:
            raise ValueError(f"Malformed scratch shard {name}")
        path = root / name
        if path.stat().st_size != shard["ids"] * 2:
            raise ValueError(f"Wrong scratch shard size: {path}")
        yield path, offset, shard["ids"], shard["sha256"]
        offset += shard["ids"]
    positions = max(0, offset - 1)
    usable = positions // length * length
    if (offset, positions, usable, usable, positions - usable) != tuple(entry[key] for key in (
        "ids", "stream_positions", "input_tokens", "target_tokens", "tail_positions"
    )):
        raise ValueError("Inconsistent scratch stream offsets or token totals")


def check_identity(manifest, assets):
    for key in ("tokenizer_revision", "tokenizer_sha256"):
        expected = assets["revision" if key == "tokenizer_revision" else key]
        if manifest.get(key) != expected:
            raise ValueError(f"Corpus {key} differs from scratch assets")


def _verify_shard(path, count, checksum, vocab_size):
    if digest(path) != checksum:
        raise ValueError(f"Packed shard checksum mismatch: {path}")
    values = np.memmap(path, dtype="<u2", mode="r", shape=(count,))
    if values.max() >= vocab_size:
        raise ValueError(f"Packed token outside vocabulary: {path}")


def _verify_document_split(root, split, entry):
    name = entry["document_hashes_file"]
    if name != f"{split}-documents.sha256":
        raise ValueError(f"Invalid document hash index for split {split}")
    path = root / name
    expected_size = entry["documents"] * 32
    if path.stat().st_size != expected_size or digest(path) != entry["ordered_document_hashes_sha256"]:
        raise ValueError(f"Document hash index size or checksum mismatch: {path}")
    limits = {"dev": (0, 5), "test": (5, 10), "train": (10, 100)}
    lower, upper = limits[split]
    with path.open("rb") as stream:
        while raw := stream.read(32 * 65536):
            prefixes = np.frombuffer(raw, dtype=">u4")[::8]
            buckets = prefixes % 100
            if np.any((buckets < lower) | (buckets >= upper)):
                raise ValueError(f"Document assigned to the wrong hold-out split: {path}")


def verify_packed(config, assets=None):
    assets = verify_assets(config.assets) if assets is None else assets
    root = Path(config.data.prepared_dir)
    manifest = _manifest(root / MANIFEST)
    check_identity(manifest, assets)
    length = config.training.seq_len
    if config.data.exclude_train_dir:
        parent, parent_hash = _excluded_corpus(config, assets)
        if manifest.get("excluded_train_manifest_sha256") != parent_hash:
            raise ValueError("Prepared data does not exclude the requested parent training corpus")
        for split in ("dev", "test"):
            if split in manifest["sets"] and parent["sets"].get(split) != manifest["sets"][split]:
                raise ValueError(f"Parent and continuation {split} sets differ")
    if (length != manifest["length"] or manifest["eos_token_id"] != assets["eos_token_id"]
            or manifest["vocab_size"] != assets["architecture"]["vocab_size"] or manifest["seed"] != config.data.seed):
        raise ValueError("Scratch corpus length, EOS, vocabulary size or data seed differs from the configuration")
    if config.data.fineweb_revision and manifest["fineweb_revision"] != config.data.fineweb_revision:
        raise ValueError("Corpus FineWeb-Edu revision differs from the configuration")
    for split, target in _targets(config).items():
        actual = manifest["sets"].get(split, {}).get("input_tokens", 0)
        if actual < target:
            raise ValueError(f"Insufficient {split} corpus: {actual:,} available input tokens; {target:,} required")
    for split, entry in manifest["sets"].items():
        _verify_document_split(root, split, entry)
        for path, _, count, checksum in _checked_shards(root, entry, length):
            _verify_shard(path, count, checksum, manifest["vocab_size"])
    return manifest


class PackedMetadata(Sequence):
    def __init__(self, split, length, count):
        self.split = split
        self.length = length
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return {"source": SOURCE, "sample_id": f"{self.split}/{index:09d}",
                "global_index": index, "offset": index * self.length}


class PackedCorpus:
    def __init__(self, path, split="train", length=None, *, verify=False):
        root = Path(path)
        self.manifest_path = root / MANIFEST
        self.manifest = _manifest(self.manifest_path)
        self.length = self.manifest["length"]
        if length is not None and length != self.length:
            raise ValueError(f"Packed corpus contains T={self.length} windows; requested T={length}")
        if split not in self.manifest["sets"]:
            raise ValueError(f"Packed split {split!r} is absent at {root}; request it during prepare_data")
        entry = self.manifest["sets"][split]
        self.tokenizer_revision = self.manifest["tokenizer_revision"]
        self.metadata = PackedMetadata(split, self.length, entry["input_tokens"] // self.length)
        self.offsets, self.arrays = [], []
        for file, offset, count, checksum in _checked_shards(root, entry, self.length):
            if verify:
                _verify_shard(file, count, checksum, self.manifest["vocab_size"])
            self.offsets.append(offset)
            self.arrays.append(np.memmap(file, dtype="<u2", mode="r", shape=(count,)))

    def __len__(self):
        return len(self.metadata)

    def batch(self, indices, device):
        meta = [self.metadata[index] for index in indices]
        values = np.empty((len(meta), self.length + 1), dtype=np.int64)
        for row, item in zip(values, meta):
            offset = item["offset"]
            written = 0
            while written < len(row):
                shard = bisect_right(self.offsets, offset) - 1
                start = offset - self.offsets[shard]
                array = self.arrays[shard]
                count = min(len(row) - written, len(array) - start)
                row[written:written + count] = array[start:start + count]
                offset += count
                written += count
        ids = torch.from_numpy(values).to(device)
        mask = torch.ones((len(meta), self.length), dtype=torch.bool, device=device)
        return ids[:, :-1], ids[:, 1:], mask, meta
