"""Phase-2 data: books cleaning, benchmark decontamination, file offsets, adding a mix."""
import sysconfig

import pytest

from slm import data as D
from slm import prepare as P

STDLIB = sysconfig.get_paths()["stdlib"]


def quiet(*a, **k):
    pass


def test_strip_gutenberg_keeps_only_the_book():
    raw = ("The Project Gutenberg eBook of X\nlicence text\n"
           "*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
           "Chapter 1. It was a dark night.\n"
           "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nmore licence")
    assert P.strip_gutenberg(raw) == "Chapter 1. It was a dark night."
    assert P.strip_gutenberg("no markers here") == "no markers here"


def test_has_ngram_finds_a_13_word_overlap_only():
    item = "one two three four five six seven eight nine ten eleven twelve thirteen"
    grams = D.ngrams(item)
    assert D.has_ngram("Intro. ONE two three four five six seven eight nine ten eleven "
                       "twelve thirteen, outro", grams)
    assert not D.has_ngram("one two three four five six seven eight nine ten eleven twelve",
                           grams)                      # only 12 words in common
    assert not D.has_ngram("anything", set())


class FakeStream:
    def __init__(self, files):
        self.files = files
        self.num_shards = len(files)

    def __iter__(self):
        return (r for f in self.files for r in f)

    def shard(self, num_shards, index):
        assert num_shards == self.num_shards
        return iter(self.files[index])


def test_start_fraction_skips_the_first_half_of_the_files():
    ds = FakeStream([[1, 2], [3], [4, 5], [6]])
    assert list(P._rows_from(ds, None, "x")) == [1, 2, 3, 4, 5, 6]
    assert list(P._rows_from(ds, 0.5, "x")) == [4, 5, 6]
    with pytest.raises(ValueError, match="cannot start past"):
        P._rows_from(FakeStream([[1, 2]]), 0.5, "x")   # one file: offset impossible


def test_second_mix_adds_data_keeps_progress_and_filters(corpus_dir, tmp_path, monkeypatch):
    data = str(tmp_path / "data")
    a = P._local_source(STDLIB, max_bytes=200_000)
    a.name = "a"
    P.prepare(data, [a], corpus_dir["tok"], train_tokens=20_000, val_tokens_per_source=2_000,
              shard_tokens=10_000, batch_docs=8, log=quiet)
    before = D.load_manifest(data)
    n_shards_before = len(before["shards"])

    first_doc = next(P._local_source(STDLIB, max_bytes=200_000)._iter)
    monkeypatch.setattr(P, "benchmark_ngrams",
                        lambda **k: (D.ngrams(first_doc), {"fake": {"items": 1, "matchable_items": 1}}))
    b = P._local_source(STDLIB, max_bytes=200_000)
    b.name, b.val = "b", False
    out = P.prepare(data, [b], corpus_dir["tok"], train_tokens=40_000, val_tokens_per_source=2_000,
                    shard_tokens=10_000, batch_docs=8, log=quiet, decontaminate=True)

    m = D.load_manifest(data)
    assert out["train_tokens"] >= 40_000
    assert m["shards"][:n_shards_before] == before["shards"]          # old shards untouched
    assert m["progress"]["a"] == before["progress"]["a"]              # first mix's position kept
    assert m["progress"]["b"]["docs"] > 0
    assert "val_b.bin" not in {s["path"] for s in m["shards"]}        # val=False: no val shard
    assert m["decontamination"]["dropped_docs"]["b"] >= 1             # the matching doc was dropped
    assert D.validate_manifest(data) == len(m["shards"])


def test_books_stream_is_cleaned_and_deduplicated(monkeypatch):
    import datasets
    book = "*** START OF THE PROJECT GUTENBERG EBOOK A ***\n" + "Call me Ishmael. " * 100
    other = "Produced by someone\n" + "It was the best of times. " * 100
    rows = [{"text": book}, {"text": book}, {"text": "tiny"}, {"text": other}]
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: FakeStream([rows]))
    it = P._open_stream({"hf_id": "x", "config": None, "split": "en", "field": "text",
                         "clean": "gutenberg"})
    got = list(it)
    assert len(got) == 2                                   # duplicate and tiny text dropped
    assert got[0].startswith("Call me Ishmael") and got[1].startswith("Produced by")
