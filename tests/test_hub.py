"""Hub storage logic, tested with a fake API (no network, no token)."""
import pytest

from slm import hub


class FakeInfo:
    def __init__(self, private):
        self.private = private


class FakeApi:
    def __init__(self, private=True, files=()):
        self.private = private
        self.files = list(files)
        self.deleted = []
        self.uploaded = []

    def create_repo(self, *a, **k):
        return None

    def repo_info(self, *a, **k):
        return FakeInfo(self.private)

    def list_repo_files(self, *a, **k):
        return list(self.files)

    def delete_file(self, path_in_repo, **k):
        self.deleted.append(path_in_repo)

    def upload_file(self, path_or_fileobj, path_in_repo, **k):
        self.uploaded.append(path_in_repo)


def test_public_repo_is_refused(monkeypatch):
    monkeypatch.setattr(hub, "_api", lambda: FakeApi(private=False))
    with pytest.raises(RuntimeError, match="PUBLIC"):
        hub.ensure_private("me/x", hub.CKPT_REPO_TYPE)


def test_private_repo_is_accepted(monkeypatch):
    monkeypatch.setattr(hub, "_api", lambda: FakeApi(private=True))
    hub.ensure_private("me/x", hub.CKPT_REPO_TYPE)


def test_prune_keeps_newest_two(monkeypatch):
    files = [f"ckpt/ckpt_{i:08d}.pt" for i in (10, 20, 30, 40)] + ["README.md"]
    fake = FakeApi(files=files)
    monkeypatch.setattr(hub, "_api", lambda: fake)
    removed = hub.prune_checkpoints("me/x", keep=2)
    assert removed == ["ckpt/ckpt_00000010.pt", "ckpt/ckpt_00000020.pt"]
    assert fake.deleted == removed


def test_latest_checkpoint_picks_highest_step(monkeypatch):
    fake = FakeApi(files=["ckpt/ckpt_00000100.pt", "ckpt/ckpt_00000900.pt", "x.bin"])
    monkeypatch.setattr(hub, "_api", lambda: fake)
    assert hub.latest_checkpoint_on_hub("me/x") == "ckpt/ckpt_00000900.pt"


def test_no_checkpoint_returns_none(monkeypatch):
    monkeypatch.setattr(hub, "_api", lambda: FakeApi(files=[]))
    assert hub.latest_checkpoint_on_hub("me/x") is None


def test_tokenizer_is_pushed_when_missing(monkeypatch, tmp_path):
    """Regression: a tokenizer missing from the Hub would be retrained on the next run."""
    from slm import prepare as P
    tok_dir = tmp_path / "data" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer.json").write_text("{}")
    fake = FakeApi(files=[])
    monkeypatch.setattr(hub, "_api", lambda: fake)
    P.push_tokenizer(str(tok_dir), str(tmp_path / "data"), "me/x", log=lambda *a: None)
    assert fake.uploaded == ["tokenizer/tokenizer.json"]


def test_tokenizer_not_pushed_twice(monkeypatch, tmp_path):
    from slm import prepare as P
    tok_dir = tmp_path / "data" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer.json").write_text("{}")
    fake = FakeApi(files=["tokenizer/tokenizer.json"])
    monkeypatch.setattr(hub, "_api", lambda: fake)
    P.push_tokenizer(str(tok_dir), str(tmp_path / "data"), "me/x", log=lambda *a: None)
    assert fake.uploaded == []


def test_refuses_to_retrain_tokenizer_when_shards_exist(tmp_path):
    from slm import prepare as P
    from slm import data as D
    import json
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps(
        {"shards": [{"split": "train", "path": "train/x.bin", "n_tokens": 1, "sha256": "0"}]}))
    import pytest as _pt
    with _pt.raises(RuntimeError, match="Refusing to train a new one"):
        P.prepare(str(data), [], str(data / "tokenizer"), 1, 1, 1, tokenizer_chars=10,
                  log=lambda *a: None)
