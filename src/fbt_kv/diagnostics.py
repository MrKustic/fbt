"""Optional held-out PG-19 and retrieval sets for the scratch tokenizer."""

import json
import random
import tempfile
from pathlib import Path

from .data import Corpus, SPLITS, _files, _finish, _make_shard, _put, _records, write_json
from .packed import check_identity
from .pretrained import digest
from .scratch_assets import tokenizer_at, verify_assets
from .synthetic import TASKS, build_example


def _put_checked(shard, index, ids, meta, vocab):
    if min(ids) < 0 or max(ids) >= min(vocab, 65536):
        raise ValueError("Diagnostic IDs outside scratch vocabulary")
    _put(shard, index, ids, meta)


def prepare_diagnostics(config):
    cfg = config.data
    if not cfg.diagnostic_dir:
        raise ValueError("Set data.diagnostic_dir for optional scratch diagnostics")
    if cfg.pg19 and not cfg.pg19_revision:
        raise ValueError("Record data.pg19_revision when preparing PG-19 diagnostics")
    root = Path(cfg.diagnostic_dir)
    if root.exists():
        raise FileExistsError(f"Diagnostics output already exists: {root}")
    from .config import is_temporal
    if is_temporal(config):
        from .temporal_assets import verify_temporal
        assets = verify_temporal(config.assets)
    else:
        assets = verify_assets(config.assets)
    vocab = assets["architecture"]["vocab_size"]
    tokenizer = tokenizer_at(config.assets.path)
    length = config.inference.length
    rng = random.Random(cfg.seed + 11)
    cases = [(task, distance) for task in TASKS for distance in cfg.distances] * cfg.synthetic_per_bin
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fbt-diagnostics-", dir=root.parent) as temp:
        stage = Path(temp) / "corpus"
        stage.mkdir()
        entries = {}
        for split in SPLITS:
            if not cases:
                continue
            name = f"{split}_synthetic_{length}"
            shard = _make_shard(stage, name, length, len(cases))
            for i, (task, distance) in enumerate(cases):
                ids, meta = build_example(tokenizer, length, distance, task, split, rng.getrandbits(63), False)
                _put_checked(shard, i, ids, {"source": "synthetic", **meta}, vocab)
            entries[name] = _finish(shard)
        if cfg.pg19:
            _pg19(config, tokenizer, stage, length, entries, vocab)
        if not entries:
            raise ValueError("Select PG-19 or a positive synthetic_per_bin with distances")
        write_json(stage / "eval_manifest.json", {"format": "fbt-scratch-diagnostics-v1", "sets": entries,
                   "tokenizer_revision": assets["revision"], "tokenizer_sha256": assets["tokenizer_sha256"],
                   "seed": cfg.seed, "pg19_revision": cfg.pg19_revision, "pg19_path": cfg.pg19})
        stage.rename(root)
    return root


def _pg19(config, tokenizer, stage, length, entries, vocab):
    count = config.data.natural_per_length
    if count < 1:
        raise ValueError("PG-19 diagnostics need a positive data.natural_per_length")
    names = {split: f"{split}_pg19_{length}" for split in SPLITS}
    shards = {split: _make_shard(stage, name, length, count) for split, name in names.items()}
    for split, dirname in (("dev", "validation"), ("test", "test")):
        root = Path(config.data.pg19) / dirname
        books = _files(root, {".txt"})
        documents = ((file.stem, file.read_text(encoding="utf-8")) for file in books) if books else _records(root)
        used = 0
        for doc_id, text in documents:
            if not text:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=length + 1)
            if len(ids) == length + 1:
                _put_checked(shards[split], used, ids, {"source": "pg19", "doc_id": doc_id, "offset": 0}, vocab)
                used += 1
                if used == count:
                    break
        if used < count:
            raise ValueError(f"Insufficient PG-19 diagnostic books in {split}: {used} available, {count} required")
    entries.update({names[split]: _finish(shard) for split, shard in shards.items()})


def open_diagnostic(config, assets):
    cfg = config.inference
    path = config.data.get("diagnostic_dir")
    if not path or cfg.suite not in {"synthetic", "pg19"} or cfg.split not in SPLITS:
        raise ValueError("Select a prepared data.diagnostic_dir with suite=synthetic or pg19 and split=dev or test")
    root = Path(path)
    manifest = json.loads((root / "eval_manifest.json").read_text())
    # The original synthetic sets record only the tokenizer.json hash.
    legacy_bpe = (assets.get("format") == "fbt-temporal-v1" and cfg.suite == "synthetic"
                  and manifest.get("tokenizer_sha256") == assets["sha256"]["tokenizer.json"])
    if not legacy_bpe:
        check_identity(manifest, assets)
    entry = manifest["sets"][f"{cfg.split}_{cfg.suite}_{cfg.length}"]
    for key in ("tokens", "metadata"):
        if digest(root / entry[key]) != entry["sha256"][key]:
            raise ValueError(f"Diagnostic checksum mismatch: {entry[key]}")
    corpus = Corpus(root, cfg.split, cfg.suite, cfg.length)
    if legacy_bpe:
        if int(corpus.ids.max()) >= assets["architecture"]["vocab_size"]:
            raise ValueError("Diagnostic IDs outside the temporal vocabulary")
        corpus.verified_bpe = True
    return corpus
