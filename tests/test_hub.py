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
