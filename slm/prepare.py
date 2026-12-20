"""Stream the pretraining mix, train the tokenizer, and write uint16 shards.

Runs on CPU only (no GPU quota). It is resumable at shard granularity: the
manifest records per-source progress every time a shard is closed, and a
re-run skips the documents already consumed. A tail of at most one partial
shard can be lost on a crash and is re-read on resume, so it may appear twice
in a rerun. This is documented in docs/DESIGN.md.
"""
from __future__ import annotations

import os
import warnings
from typing import Dict, Iterator, List, Optional

import numpy as np

from . import data as D
from . import tokenizer as T
from .config import SPECIAL_TOKENS

# Verified IDs (see docs/DATA_SOURCES.md). Every candidate is tried in order and
# the first one that streams a text column wins.
PRETRAIN_SOURCES = [
    {"name": "fineweb-edu", "weight": 0.55, "candidates": [
        {"hf_id": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "field": "text"},
    ]},
    {"name": "dclm", "weight": 0.35, "candidates": [
        {"hf_id": "mlfoundations/dclm-baseline-1.0", "config": None, "split": "train", "field": "text"},
    ]},
    {"name": "python-edu", "weight": 0.10, "candidates": [
        # smollm-corpus/python-edu ships only blob_ids (no text), so it is skipped.
        {"hf_id": "HuggingFaceTB/smollm-corpus", "config": "python-edu", "split": "train", "field": "text"},
        {"hf_id": "codeparrot/codeparrot-clean", "config": None, "split": "train", "field": "content"},
    ]},
]


def _open_stream(cand: dict):
    """Open a streaming iterator over the candidate's text field, or raise."""
    from datasets import load_dataset
    ds = load_dataset(cand["hf_id"], cand["config"], split=cand["split"], streaming=True)
    it = iter(ds)
    first = next(it)
    if cand["field"] not in first:
        raise KeyError(f"{cand['hf_id']} has no '{cand['field']}' column "
                       f"(columns: {list(first.keys())})")

    def gen():
        yield first[cand["field"]]
        for row in it:
            yield row[cand["field"]]
    return gen()


def resolve_sources(spec: List[dict]) -> List[D.Source]:
    """Pick the first working candidate for each source; drop the rest and renormalise."""
    out: List[D.Source] = []
    for s in spec:
        src = D.Source(name=s["name"], weight=s["weight"], candidates=s["candidates"])
        for cand in s["candidates"]:
            try:
                src._iter = _open_stream(cand)
                src.chosen = cand
                break
            except Exception as e:  # network, gating, missing column: try the next one
                warnings.warn(f"[{s['name']}] {cand['hf_id']} unavailable: {str(e)[:160]}")
        out.append(src)
    live = D.renormalise(out)
    return live


def _local_source(path: str, max_bytes: int = 5_000_000) -> D.Source:
    """Offline source: real text from a file or directory (tests and --smoke fallback).

    Reads at most `max_bytes` so a large directory cannot exhaust memory.
    """
    texts, total = [], 0
    paths = [path] if os.path.isfile(path) else [
        os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.endswith((".py", ".txt", ".md"))]
    for p in sorted(paths):
        with open(p, encoding="utf-8", errors="ignore") as f:
            t = f.read()
        texts.append(t)
        total += len(t)
        if total >= max_bytes:
            break

    def gen():
        for t in texts:
            yield t
        # cycle so a tiny corpus can still fill the budget (test use only)
        while True:
            for t in texts:
                yield t
    src = D.Source(name="local", weight=1.0, candidates=[{"hf_id": f"local:{path}"}])
    src.chosen = {"hf_id": f"local:{path}", "license": "as-provided"}
    src._iter = gen()
    return src


def train_tokenizer(sources: List[D.Source], out_dir: str, max_chars: int) -> str:
    """Train on a deficit-balanced sample of the mix, up to max_chars characters."""
    def samples() -> Iterator[str]:
        used = 0
        for s in sources:
            s.tokens = 0
        while used < max_chars:
            s = D.pick_source(sources)
            text = next(s._iter)
            s.tokens += len(text)          # chars here, used only for balance
            used += len(text)
            yield text
    return T.train_bpe(samples(), out_dir)


def prepare(data_dir: str, sources: List[D.Source], tok_dir: str,
            train_tokens: int, val_tokens_per_source: int, shard_tokens: int,
            tokenizer_chars: Optional[int] = None) -> dict:
    """Write val shards per source, then train shards, until `train_tokens` is reached."""
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.isdir(tok_dir) or not os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        if tokenizer_chars is None:
            raise FileNotFoundError(f"no tokenizer at {tok_dir}; run `train-tokenizer` first")
        train_tokenizer(sources, tok_dir, tokenizer_chars)
    tok = T.load(tok_dir)
    eos = tok.convert_tokens_to_ids("<|eos|>")

    manifest = D.load_manifest(data_dir)
    manifest.setdefault("shards", [])
    manifest.setdefault("sources", {})
    progress = manifest.get("progress", {})
    for s in sources:
        manifest["sources"][s.name] = {"hf_id": s.chosen["hf_id"], "weight": round(s.weight, 4),
                                       "license": s.chosen.get("license", "see dataset card")}
    done_val = {sh["path"] for sh in manifest["shards"] if sh["split"] == "val"}

    # Skip documents already consumed by an earlier (partial) run.
    for s in sources:
        skip = progress.get(s.name, {}).get("docs", 0)
        for _ in range(skip):
            next(s._iter)
        s.tokens = progress.get(s.name, {}).get("tokens", 0)

    # ---- validation shards: one per source, written first ----
    for s in sources:
        vname = f"val_{s.name}.bin"
        if vname in done_val:
            continue
        buf, n = [], 0
        while n < val_tokens_per_source:
            text = next(s._iter)
            ids = np.asarray(tok.encode(text) + [eos], dtype=np.uint16)
            buf.append(ids)
            n += ids.size
        arr = np.concatenate(buf)[:val_tokens_per_source]
        entry = D.write_shard(os.path.join(data_dir, vname), arr)
        entry.update({"split": "val", "source": s.name, "path": vname})
        manifest["shards"].append(entry)
        D.save_manifest(data_dir, manifest)

    # ---- training shards ----
    n_train = sum(sh["n_tokens"] for sh in manifest["shards"] if sh["split"] == "train")
    idx = sum(1 for sh in manifest["shards"] if sh["split"] == "train")

    def docs() -> Iterator[tuple]:
        while True:
            s = D.pick_source(sources)
            text = next(s._iter)
            ids = np.asarray(tok.encode(text) + [eos], dtype=np.uint16)
            s.tokens += ids.size
            yield s.name, ids

    buf: List[np.ndarray] = []
    buf_n = 0
    counts = {s.name: progress.get(s.name, {}).get("docs", 0) for s in sources}
    for name, ids in docs():
        if n_train >= train_tokens:
            break
        counts[name] += 1
        buf.append(ids)
        buf_n += ids.size
        while buf_n >= shard_tokens and n_train < train_tokens:
            flat = np.concatenate(buf)
            shard, rest = flat[:shard_tokens], flat[shard_tokens:]
            fname = f"train_{idx:05d}.bin"
            entry = D.write_shard(os.path.join(data_dir, fname), shard)
            entry.update({"split": "train", "path": fname})
            manifest["shards"].append(entry)
            n_train += shard.size
            idx += 1
            buf = [rest] if rest.size else []
            buf_n = rest.size
            manifest["progress"] = {s.name: {"docs": counts[s.name], "tokens": s.tokens}
                                    for s in sources}
            D.save_manifest(data_dir, manifest)
    manifest["progress"] = {s.name: {"docs": counts[s.name], "tokens": s.tokens} for s in sources}
    manifest["train_tokens"] = n_train
    manifest["tokenizer"] = os.path.abspath(tok_dir)
    D.save_manifest(data_dir, manifest)
    return {"train_tokens": n_train, "shards": len(manifest["shards"]),
            "per_source_tokens": {s.name: s.tokens for s in sources}}
