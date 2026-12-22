"""Token shards, deterministic batch sampling, and source mixing.

Shard format: a flat little-endian uint16 array (vocab 32768 fits in 16 bits),
with <|eos|> between documents. Each shard is written to a temp file and renamed,
so a crash never leaves a half-written shard that looks complete.

Batch sampling is a *pure function* of (seed, global_index):

    rng = np.random.default_rng([seed, global_index])
    starts = rng.integers(0, N - T - 1, size=B)

A rank's data is therefore determined by its global index alone. Resume just
resumes the index, so the same batches come back in the same order, with no
data-loader state to save.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

SHARD_DTYPE = np.uint16


# --------------------------------------------------------------------------- #
# Writing shards
# --------------------------------------------------------------------------- #
def write_shard(path: str, tokens: np.ndarray) -> Dict[str, object]:
    """Atomically write a uint16 shard and return its manifest entry."""
    tokens = np.asarray(tokens, dtype=SHARD_DTYPE)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(tokens.tobytes())
    os.replace(tmp, path)
    return {"path": os.path.basename(path), "n_tokens": int(tokens.size),
            "sha256": hashlib.sha256(tokens.tobytes()).hexdigest()}


def verify_shard(path: str, expected: Dict[str, object]) -> None:
    """Raise if the shard's size or checksum disagrees with the manifest."""
    size = os.path.getsize(path)
    if size != expected["n_tokens"] * np.dtype(SHARD_DTYPE).itemsize:
        raise ValueError(f"{path}: size {size} does not match manifest")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"{path}: sha256 mismatch")


# --------------------------------------------------------------------------- #
# Reading and sampling
# --------------------------------------------------------------------------- #
class TokenStore:
    """Several shards presented as one long token array (memory-mapped)."""

    def __init__(self, paths: Sequence[str]):
        self.paths = list(paths)
        self.maps = [np.memmap(p, dtype=SHARD_DTYPE, mode="r") for p in self.paths]
        self.sizes = np.array([m.shape[0] for m in self.maps], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        self.total = int(self.offsets[-1])

    def read(self, start: int, length: int) -> np.ndarray:
        """Read `length` tokens starting at global position `start`, crossing shards."""
        out = np.empty(length, dtype=np.int64)
        got, pos = 0, start
        while got < length:
            s = int(np.searchsorted(self.offsets, pos, side="right") - 1)
            local = pos - self.offsets[s]
            take = min(length - got, int(self.sizes[s] - local))
            out[got:got + take] = self.maps[s][local:local + take]
            got += take
            pos += take
        return out


def sample_starts(seed: int, global_index: int, batch: int, seq_len: int, total: int) -> np.ndarray:
    """Pure function: the B window starts used for batch `global_index`."""
    if total <= seq_len + 1:
        raise ValueError("token store smaller than one sequence")
    rng = np.random.default_rng([seed, global_index])
    return rng.integers(0, total - seq_len - 1, size=batch)


def get_batch(store: TokenStore, seed: int, global_index: int,
              batch: int, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (x, y) int64 arrays of shape (batch, seq_len). y is x shifted by one."""
    starts = sample_starts(seed, global_index, batch, seq_len, store.total)
    x = np.stack([store.read(int(s), seq_len + 1) for s in starts])
    return x[:, :-1], x[:, 1:]


# --------------------------------------------------------------------------- #
# Source mixing
# --------------------------------------------------------------------------- #
@dataclass
class Source:
    name: str
    weight: float
    candidates: List[dict]          # ordered list of {hf_id, config, split, field, license}
    chosen: Optional[dict] = None   # filled in when a candidate loads successfully
    tokens: int = 0                 # running token count (for the deficit scheduler)
    val: bool = True                # write a validation shard for this source


def renormalise(sources: List[Source]) -> List[Source]:
    """Give the weights of unavailable sources to the others, pro rata."""
    live = [s for s in sources if s.chosen is not None]
    total = sum(s.weight for s in live)
    if total <= 0:
        raise RuntimeError("no data source is available")
    for s in live:
        s.weight = s.weight / total
    return live


def pick_source(sources: List[Source]) -> Source:
    """Deficit scheduler: the source furthest below its target token share goes next.

    This gives the mix by *tokens*, not by documents. A plain per-document random
    draw would over-weight short-document sources.
    """
    total = sum(s.tokens for s in sources)
    best, best_gap = None, None
    for s in sources:
        target = s.weight * (total + 1)
        gap = target - s.tokens
        if best is None or gap > best_gap:
            best, best_gap = s, gap
    return best


def pack_documents(docs: Iterable[np.ndarray], eos_id: int, shard_tokens: int) -> Iterator[np.ndarray]:
    """Concatenate tokenised docs (each already ending in EOS) into fixed-size shards."""
    buf: List[np.ndarray] = []
    n = 0
    for d in docs:
        buf.append(d)
        n += d.size
        while n >= shard_tokens:
            flat = np.concatenate(buf)
            yield flat[:shard_tokens]
            rest = flat[shard_tokens:]
            buf = [rest] if rest.size else []
            n = rest.size
    if n:
        yield np.concatenate(buf)


# --------------------------------------------------------------------------- #
# Decontamination (13-gram overlap with benchmark test sets)
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"[a-z0-9]+")


def ngrams(text: str, n: int = 13) -> set:
    words = _WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def has_ngram(text: str, grams: set, n: int = 13) -> bool:
    """True if the text shares at least one n-gram with `grams` (stops at the first hit)."""
    if not grams:
        return False
    words = _WORD.findall(text.lower())
    return any(tuple(words[i:i + n]) in grams for i in range(len(words) - n + 1))


def contamination_report(train_docs: Iterable[str], eval_docs: Iterable[str], n: int = 13) -> dict:
    """Fraction of eval docs that share at least one n-gram with the training text."""
    eval_list = list(eval_docs)
    eval_index: Dict[tuple, List[int]] = {}
    for i, d in enumerate(eval_list):
        for g in ngrams(d, n):
            eval_index.setdefault(g, []).append(i)
    hit = set()
    scanned = 0
    for d in train_docs:
        scanned += 1
        for g in ngrams(d, n):
            if g in eval_index:
                hit.update(eval_index[g])
    return {"n": n, "eval_docs": len(eval_list), "train_docs_scanned": scanned,
            "eval_docs_with_overlap": len(hit),
            "overlap_fraction": (len(hit) / len(eval_list)) if eval_list else 0.0}


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def load_manifest(data_dir: str) -> dict:
    p = os.path.join(data_dir, "manifest.json")
    if not os.path.exists(p):
        return {"shards": [], "sources": {}}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_manifest(data_dir: str, manifest: dict) -> None:
    tmp = os.path.join(data_dir, "manifest.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, os.path.join(data_dir, "manifest.json"))


def shards_for(data_dir: str, split: str) -> List[str]:
    m = load_manifest(data_dir)
    return [os.path.join(data_dir, s["path"]) for s in m["shards"] if s["split"] == split]


def validate_manifest(data_dir: str) -> int:
    """Check every shard in the manifest. Returns the number of shards verified."""
    m = load_manifest(data_dir)
    for s in m["shards"]:
        verify_shard(os.path.join(data_dir, s["path"]), s)
    return len(m["shards"])
