"""Stream the pretraining mix, train the tokenizer, and write uint16 shards.

Runs on CPU only (no GPU quota). It is resumable at shard granularity: the
manifest records per-source progress every time a shard is closed, and a
re-run skips the documents already consumed. A tail of at most one partial
shard can be lost on a crash and is re-read on resume, so it may appear twice
in a rerun. This is documented in docs/DESIGN.md.
"""
from __future__ import annotations

import os
import time
import warnings
from typing import Iterator, List, Optional

import numpy as np

from . import data as D
from . import tokenizer as T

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


def _encode_texts(tok, texts: List[str], eos: int) -> List[np.ndarray]:
    """Batch-encode documents (much faster than one call per document)."""
    encs = tok(texts, add_special_tokens=False)["input_ids"]
    return [np.asarray(ids + [eos], dtype=np.uint16) for ids in encs]


def _batched_docs(sources: List[D.Source], tok, eos: int, batch_docs: int) -> Iterator[tuple]:
    """Yield (source_name, token_array) forever, mixing sources by the deficit rule.

    Documents are picked in batches and encoded together. Token counts are
    estimated (chars/4) while picking and corrected after encoding, so the mix
    stays close to the target weights within a batch.
    """
    while True:
        picks = []
        for _ in range(batch_docs):
            s = D.pick_source(sources)
            text = next(s._iter)
            est = max(1, len(text) // 4)
            s.tokens += est
            picks.append((s, text, est))
        encoded = _encode_texts(tok, [t for _, t, _ in picks], eos)
        for (s, _, est), ids in zip(picks, encoded):
            s.tokens += ids.size - est
            yield s.name, ids


def push_tokenizer(tok_dir: str, data_dir: str, hub_repo: str, log=print) -> None:
    """Make sure the tokenizer is on the Hub. Without it, a later run would train a
    NEW tokenizer whose ids do not match the shards already uploaded."""
    from . import hub
    existing = set(hub.list_files(hub_repo, hub.DATA_REPO_TYPE))
    if "tokenizer/tokenizer.json" in existing:
        return
    for root, _, files in os.walk(tok_dir):
        for f in files:
            local = os.path.join(root, f)
            rel = os.path.relpath(local, data_dir).replace(os.sep, "/")
            hub.upload_file(local, rel, hub_repo, hub.DATA_REPO_TYPE, message="tokenizer")
    log(f"[hub] tokenizer uploaded to {hub_repo}")


def prepare(data_dir: str, sources: List[D.Source], tok_dir: str,
            train_tokens: int, val_tokens_per_source: int, shard_tokens: int,
            tokenizer_chars: Optional[int] = None, hub_repo: Optional[str] = None,
            batch_docs: int = 256, log=print) -> dict:
    """Write val shards per source, then train shards, until `train_tokens` is reached.

    If hub_repo is given, the repo is created private if needed, the existing
    manifest/shards/tokenizer are pulled first (so a later commit adds tokens
    instead of starting over), and every new shard plus the manifest is uploaded
    as soon as it is written.
    """
    t_start = time.time()
    os.makedirs(data_dir, exist_ok=True)
    if hub_repo:
        from . import hub
        hub.ensure_private(hub_repo, hub.DATA_REPO_TYPE)
        log(f"[hub] pulling existing data from private repo {hub_repo} ...")
        hub.download_patterns(hub_repo, hub.DATA_REPO_TYPE, data_dir,
                              ["manifest.json", "*.bin", "train/*.bin", "tokenizer/*"])

    tok_dir = tok_dir or os.path.join(data_dir, "tokenizer")
    if not os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        if any(sh.get("split") == "train" for sh in D.load_manifest(data_dir).get("shards", [])):
            raise RuntimeError(
                "train shards exist but the tokenizer is missing. Refusing to train a new one, "
                "because its ids would not match the existing shards. Restore the tokenizer first.")
        if tokenizer_chars is None:
            raise FileNotFoundError(f"no tokenizer at {tok_dir}; train it first")
        log(f"[tokenizer] training on ~{tokenizer_chars:,} chars ...")
        train_tokenizer(sources, tok_dir, tokenizer_chars)
        log(f"[tokenizer] saved to {tok_dir} ({time.time() - t_start:.0f}s)")
    if hub_repo:
        push_tokenizer(tok_dir, data_dir, hub_repo, log)
    tok = T.load(tok_dir)
    eos = tok.convert_tokens_to_ids("<|eos|>")

    manifest = D.load_manifest(data_dir)
    manifest.setdefault("shards", [])
    manifest.setdefault("sources", {})
    progress = manifest.get("progress", {})
    for s in sources:
        manifest["sources"][s.name] = {"hf_id": s.chosen["hf_id"], "weight": round(s.weight, 4),
                                       "license": s.chosen.get("license", "see dataset card")}

    def push(local_path: str) -> None:
        """Upload one file to the Hub as it is written (no-op without hub_repo)."""
        if not hub_repo:
            return
        from . import hub
        rel = os.path.relpath(local_path, data_dir).replace(os.sep, "/")
        hub.upload_file(local_path, rel, hub_repo, hub.DATA_REPO_TYPE)

    def save() -> None:
        D.save_manifest(data_dir, manifest)
        push(os.path.join(data_dir, "manifest.json"))

    # Skip documents already consumed by an earlier (partial) run.
    for s in sources:
        skip = progress.get(s.name, {}).get("docs", 0)
        if skip:
            log(f"[resume] skipping {skip} already-consumed docs from {s.name}")
        for _ in range(skip):
            next(s._iter)
        s.tokens = progress.get(s.name, {}).get("tokens", 0)

    done_val = {sh["path"] for sh in manifest["shards"] if sh["split"] == "val"}

    # ---- validation shards: one per source, written first ----
    for s in sources:
        vname = f"val_{s.name}.bin"
        if vname in done_val:
            continue
        buf, n = [], 0
        while n < val_tokens_per_source:
            texts = [next(s._iter) for _ in range(batch_docs)]
            for ids in _encode_texts(tok, texts, eos):
                buf.append(ids)
                n += ids.size
        arr = np.concatenate(buf)[:val_tokens_per_source]
        entry = D.write_shard(os.path.join(data_dir, vname), arr)
        entry.update({"split": "val", "source": s.name, "path": vname})
        manifest["shards"].append(entry)
        push(os.path.join(data_dir, vname))   # shard first, then the manifest that points to it
        save()
        log(f"[val] {s.name}: {arr.size:,} tokens")

    # ---- training shards ----
    n_train = sum(sh["n_tokens"] for sh in manifest["shards"] if sh["split"] == "train")
    idx = sum(1 for sh in manifest["shards"] if sh["split"] == "train")
    start_train = n_train
    counts = {s.name: progress.get(s.name, {}).get("docs", 0) for s in sources}

    def progress_snapshot() -> dict:
        return {s.name: {"docs": counts[s.name], "tokens": s.tokens} for s in sources}

    buf: List[np.ndarray] = []
    buf_n = 0
    t_train = time.time()
    if n_train < train_tokens:
        log(f"[train] target {train_tokens:,} tokens; already have {n_train:,}")
    for name, ids in _batched_docs(sources, tok, eos, batch_docs):
        if n_train >= train_tokens:
            break
        counts[name] += 1
        buf.append(ids)
        buf_n += ids.size
        while buf_n >= shard_tokens and n_train < train_tokens:
            flat = np.concatenate(buf)
            shard, rest = flat[:shard_tokens], flat[shard_tokens:]
            fname = f"train/train_{idx:05d}.bin"
            os.makedirs(os.path.join(data_dir, "train"), exist_ok=True)
            entry = D.write_shard(os.path.join(data_dir, fname), shard)
            entry.update({"split": "train", "path": fname})
            manifest["shards"].append(entry)
            n_train += shard.size
            idx += 1
            buf = [rest] if rest.size else []
            buf_n = rest.size
            manifest["progress"] = progress_snapshot()
            push(os.path.join(data_dir, fname))   # shard first, then the manifest that points to it
            save()
            elapsed = time.time() - t_train
            done = n_train - start_train
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (train_tokens - n_train) / rate / 60 if rate > 0 else float("nan")
            log(f"[train] shard {idx}: {n_train:,}/{train_tokens:,} tokens "
                f"({100 * n_train / train_tokens:.1f}%) | {rate:,.0f} tok/s | ETA {eta:.0f} min | "
                + ", ".join(f"{s.name}={s.tokens:,}" for s in sources))

    manifest["progress"] = progress_snapshot()
    manifest["train_tokens"] = n_train
    manifest["tokenizer"] = os.path.abspath(tok_dir)
    save()
    log(f"[done] {n_train:,} train tokens in {len(manifest['shards'])} shards "
        f"({(time.time() - t_start) / 60:.1f} min)")
    return {"train_tokens": n_train, "shards": len(manifest["shards"]),
            "per_source_tokens": {s.name: s.tokens for s in sources}}
