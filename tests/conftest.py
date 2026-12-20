"""Shared fixtures. The corpus is REAL text: the Python standard library source
shipped with this interpreter (no synthetic or toy corpora)."""
import glob
import os
import sysconfig

import numpy as np
import pytest

from slm import data as D
from slm import tokenizer as T

VOCAB = 512  # matches the "tiny" preset


def _stdlib_texts(max_bytes=400_000):
    root = sysconfig.get_paths()["stdlib"]
    texts, total = [], 0
    for p in sorted(glob.glob(os.path.join(root, "*.py"))):
        try:
            with open(p, encoding="utf-8") as f:
                t = f.read()
        except (UnicodeDecodeError, OSError):
            continue
        texts.append(t)
        total += len(t)
        if total >= max_bytes:
            break
    return texts


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory):
    """A data dir with a tokenizer, one train shard and one val shard (real text)."""
    root = tmp_path_factory.mktemp("corpus")
    texts = _stdlib_texts()
    tok_dir = str(root / "tok")
    T.train_bpe(iter(texts), tok_dir, vocab_size=VOCAB)
    tok = T.load(tok_dir)
    eos = tok.convert_tokens_to_ids("<|eos|>")
    ids = []
    for t in texts:
        ids.append(np.asarray(tok.encode(t) + [eos], dtype=np.uint16))
    flat = np.concatenate(ids)
    split = int(len(flat) * 0.9)
    data_dir = str(root / "data")
    os.makedirs(data_dir, exist_ok=True)
    manifest = {"shards": [], "sources": {}}
    e = D.write_shard(os.path.join(data_dir, "train_00000.bin"), flat[:split])
    e.update({"split": "train", "path": "train_00000.bin"})
    manifest["shards"].append(e)
    v = D.write_shard(os.path.join(data_dir, "val_local.bin"), flat[split:])
    v.update({"split": "val", "source": "local", "path": "val_local.bin"})
    manifest["shards"].append(v)
    D.save_manifest(data_dir, manifest)
    return {"root": str(root), "data": data_dir, "tok": tok_dir}
