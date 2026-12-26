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


class _Lfs:
    def __init__(self, sha256):
        self.sha256 = sha256


class _TreeFile:
    def __init__(self, path, sha256=None):
        self.path, self.lfs = path, (_Lfs(sha256) if sha256 else None)


class _LfsFile:
    def __init__(self, filename, oid, size):
        self.filename, self.file_oid, self.size = filename, oid, size


class StorageApi(FakeApi):
    def __init__(self, tree, lfs):
        super().__init__()
        self.tree, self.lfs, self.purged = tree, lfs, []

    def list_repo_tree(self, *a, **k):
        return list(self.tree)

    def list_lfs_files(self, *a, **k):
        return list(self.lfs)

    def permanently_delete_lfs_files(self, repo, files, **k):
        self.purged += [f.filename for f in files]


def test_free_deleted_checkpoints_purges_only_history(monkeypatch):
    """Regression: pruned checkpoints stayed in history and filled the private storage."""
    api = StorageApi(
        tree=[_TreeFile("ckpt/ckpt_00000300.pt", "c"), _TreeFile("ckpt/ckpt_00000400.pt", "d"),
              _TreeFile("README.md")],
        lfs=[_LfsFile("ckpt/ckpt_00000100.pt", "a", 1_500_000_000),
             _LfsFile("ckpt/ckpt_00000200.pt", "b", 1_500_000_000),
             _LfsFile("ckpt/ckpt_00000300.pt", "c", 1_500_000_000),    # current: kept
             _LfsFile("ckpt/ckpt_00000400.pt", "d", 1_500_000_000),    # current: kept
             _LfsFile("ckpt/ckpt_00000400.pt", "e", 1_500_000_000),    # older copy, same name
             _LfsFile("export/model.safetensors", "f", 500_000_000)])  # not a checkpoint: kept
    monkeypatch.setattr(hub, "_api", lambda: api)
    assert hub.free_deleted_checkpoints("me/x") == 3 * 1_500_000_000
    assert api.purged == ["ckpt/ckpt_00000100.pt", "ckpt/ckpt_00000200.pt", "ckpt/ckpt_00000400.pt"]


def test_nothing_to_free_makes_no_delete_call(monkeypatch):
    api = StorageApi(tree=[_TreeFile("ckpt/ckpt_00000300.pt", "c")],
                     lfs=[_LfsFile("ckpt/ckpt_00000300.pt", "c", 1)])
    monkeypatch.setattr(hub, "_api", lambda: api)
    assert hub.free_deleted_checkpoints("me/x") == 0 and api.purged == []


class PublishApi:
    def __init__(self, private=True):
        self.private, self.created, self.uploaded = private, [], []

    def create_repo(self, repo, **k):
        self.created.append((repo, k))

    def repo_info(self, repo, **k):
        return FakeInfo(self.private)

    def upload_folder(self, **k):
        self.uploaded.append(k)


def _publish(monkeypatch, api, *argv):
    import huggingface_hub
    from slm import cli
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **k: api)
    return cli.main(["publish", *argv])


def test_publish_space_is_private_docker_and_skips_checkpoints(monkeypatch, tmp_path):
    api = PublishApi()
    assert _publish(monkeypatch, api, "--repo", "me/demo", "--folder", str(tmp_path),
                    "--repo-type", "space", "--yes") == 0
    repo, kw = api.created[0]
    assert repo == "me/demo" and kw["private"] is True and kw["space_sdk"] == "docker"
    up = api.uploaded[0]
    assert up["repo_type"] == "space" and "*.pt" in up["ignore_patterns"]


def test_publish_refuses_public_repo_and_needs_yes(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="PUBLIC"):
        _publish(monkeypatch, PublishApi(private=False), "--repo", "me/m", "--folder", str(tmp_path), "--yes")
    api = PublishApi()
    assert _publish(monkeypatch, api, "--repo", "me/m", "--folder", str(tmp_path)) == 3
    assert api.uploaded == []


def test_compat_tokenizer_config_reads_in_old_and_new_formats(tmp_path):
    import json
    from slm.export import compat_tokenizer_config
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "backend": "tokenizers", "tokenizer_class": "TokenizersBackend", "bos_token": "<|bos|>",
        "eos_token": "<|im_end|>", "pad_token": "<|eos|>", "extra_special_tokens": ["<|im_start|>", "<|im_end|>"],
        "model_max_length": 10 ** 30}))
    fixed = compat_tokenizer_config(str(tmp_path))
    assert fixed["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert fixed["additional_special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert fixed["model_max_length"] == 1024 and "backend" not in fixed
    assert json.loads((tmp_path / "tokenizer_config.json").read_text()) == fixed


class WebApi:
    def __init__(self, private=False, cfg_dir=None):
        self.private, self.cfg_dir, self.commits, self.created, self.folders = private, cfg_dir, [], [], []

    def repo_info(self, repo, **k):
        return FakeInfo(self.private)

    def hf_hub_download(self, repo, filename, local_dir):
        import json, os
        p = os.path.join(local_dir, filename)
        with open(p, "w") as f:
            json.dump({"tokenizer_class": "TokenizersBackend", "eos_token": "<|im_end|>",
                       "extra_special_tokens": ["<|im_end|>"]}, f)
        return p

    def create_commit(self, repo, operations, **k):
        import json
        self.commits.append({op.path_in_repo: op for op in operations})
        self.cfg = json.load(open(operations[1].path_or_fileobj))

    def create_repo(self, repo, **k):
        self.created.append((repo, k))

    def upload_folder(self, **k):
        self.folders.append(k)


def test_publish_web_adds_onnx_and_static_space(tmp_path):
    from slm.webdemo import publish_web_demo
    onnx = tmp_path / "model_quantized.onnx"
    onnx.write_bytes(b"x")
    api = WebApi()
    out = publish_web_demo("me/m", "me/demo", str(onnx), str(tmp_path), api=api, log=lambda *a: None)
    assert set(api.commits[0]) == {"onnx/model_quantized.onnx", "tokenizer_config.json"}
    assert api.cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert api.created[0][1]["space_sdk"] == "static" and api.folders[0]["repo_type"] == "space"
    assert out["space"] == "https://huggingface.co/spaces/me/demo"


def test_publish_web_refuses_a_private_model(tmp_path):
    from slm.webdemo import publish_web_demo
    with pytest.raises(SystemExit, match="needs a public model"):
        publish_web_demo("me/m", "me/demo", "x.onnx", str(tmp_path), api=WebApi(private=True))
