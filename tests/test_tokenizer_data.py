import os

import numpy as np
import pytest

from slm import data as D
from slm import tokenizer as T
from slm.config import SPECIAL_TOKENS


def test_special_tokens_have_lowest_ids_and_roundtrip(corpus_dir):
    tok = T.load(corpus_dir["tok"])
    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.convert_tokens_to_ids(t) == i, t
    assert tok.bos_token == "<|bos|>" and tok.eos_token == "<|eos|>"


def test_bpe_roundtrip_is_lossless_including_unicode_and_specials(corpus_dir):
    tok = T.load(corpus_dir["tok"])
    s = "def f(x):\n    return x**2  # café — 日本語 🚀\n"
    ids = tok.encode(s)
    assert tok.decode(ids) == s
    # special tokens are atomic, not split into bytes
    ids2 = tok.encode("<|im_start|>user\nhi<|im_end|>")
    assert tok.convert_tokens_to_ids("<|im_start|>") in ids2
    assert tok.convert_tokens_to_ids("<|im_end|>") in ids2


def test_shard_write_verify_and_tamper_detection(tmp_path):
    arr = np.arange(1000, dtype=np.uint16)
    p = str(tmp_path / "s.bin")
    entry = D.write_shard(p, arr)
    D.verify_shard(p, entry)                       # clean shard passes
    with open(p, "r+b") as f:                      # flip one byte
        f.seek(10)
        f.write(b"\xff")
    with pytest.raises(ValueError, match="sha256"):
        D.verify_shard(p, entry)


def test_shard_size_mismatch_detected(tmp_path):
    p = str(tmp_path / "s.bin")
    entry = D.write_shard(p, np.arange(50, dtype=np.uint16))
    entry["n_tokens"] = 51
    with pytest.raises(ValueError, match="size"):
        D.verify_shard(p, entry)


def test_tokenstore_reads_across_shard_boundaries(tmp_path):
    a = np.arange(0, 10, dtype=np.uint16)
    b = np.arange(10, 25, dtype=np.uint16)
    pa, pb = str(tmp_path / "a.bin"), str(tmp_path / "b.bin")
    D.write_shard(pa, a)
    D.write_shard(pb, b)
    st = D.TokenStore([pa, pb])
    assert st.total == 25
    assert st.read(7, 6).tolist() == [7, 8, 9, 10, 11, 12]


def test_batch_sampling_is_a_pure_function_of_index(corpus_dir):
    st = D.TokenStore(D.shards_for(corpus_dir["data"], "train"))
    x1, y1 = D.get_batch(st, seed=1, global_index=42, batch=4, seq_len=16)
    x2, y2 = D.get_batch(st, seed=1, global_index=42, batch=4, seq_len=16)
    x3, _ = D.get_batch(st, seed=1, global_index=43, batch=4, seq_len=16)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    assert not np.array_equal(x1, x3)
    assert np.array_equal(x1[:, 1:], y1[:, :-1])   # y is x shifted by one


def test_manifest_validates_all_shards(corpus_dir):
    assert D.validate_manifest(corpus_dir["data"]) == 2


def test_pick_source_follows_token_weights():
    srcs = [D.Source("a", 0.7, []), D.Source("b", 0.3, [])]
    for s in srcs:
        s.chosen = {"hf_id": s.name}
    counts = {"a": 0, "b": 0}
    for _ in range(1000):
        s = D.pick_source(srcs)
        s.tokens += 10
        counts[s.name] += 1
    assert abs(counts["a"] / 1000 - 0.7) < 0.02


def test_renormalise_drops_unavailable_and_rescales():
    a, b, c = D.Source("a", 0.55, []), D.Source("b", 0.35, []), D.Source("c", 0.10, [])
    a.chosen, c.chosen = {"x": 1}, {"x": 1}
    live = D.renormalise([a, b, c])
    assert [s.name for s in live] == ["a", "c"]
    assert abs(sum(s.weight for s in live) - 1.0) < 1e-9


def test_contamination_detects_13gram_overlap():
    shared = "the quick brown fox jumps over the lazy dog while the cat watches quietly from the window"
    train = ["unrelated text about gardening and soil " * 3, "prefix " + shared + " suffix"]
    evals = [shared, "a completely different sentence with no overlap whatsoever at all here ok"]
    rep = D.contamination_report(train, evals, n=13)
    assert rep["eval_docs_with_overlap"] == 1
    assert rep["overlap_fraction"] == 0.5


def test_pack_documents_fills_exact_shards():
    docs = [np.arange(7, dtype=np.uint16), np.arange(7, 20, dtype=np.uint16)]
    shards = list(D.pack_documents(docs, eos_id=0, shard_tokens=5))
    assert [s.size for s in shards] == [5, 5, 5, 5]
    assert np.concatenate(shards).tolist() == list(range(20))
