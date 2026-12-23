"""Resumable training: determinism, overfit, and non-finite handling (CPU, fp32)."""
import os

import torch

from slm import data as D
from slm.config import ModelConfig, TrainConfig
from slm.train import Trainer


def _mcfg(vocab=512):
    return ModelConfig(vocab_size=vocab, n_layer=2, n_embd=64, n_head=4, n_kv_head=2,
                       head_dim=16, d_ff=128, block_size=64)


def _tcfg(out, **kw):
    base = dict(seq_len=32, micro_batch=2, grad_accum=2, peak_lr=3e-3, warmup_steps=2,
                total_steps=12, eval_every=10_000, eval_batches=2, ckpt_every_min=1e9,
                out_dir=out, seed=7)
    base.update(kw)
    return TrainConfig(**base)


def _stores(corpus):
    train = D.TokenStore(D.shards_for(corpus["data"], "train"))
    val = {"local": D.TokenStore(D.shards_for(corpus["data"], "val"))}
    return train, val


def _run(corpus, out, max_steps, **kw):
    """Build everything FROM SCRATCH (fresh objects), resume if a checkpoint exists."""
    tc = _tcfg(out, **kw)
    tr = Trainer(_mcfg(), tc, out, device=torch.device("cpu"))
    tr.build()
    tr.resume_if_any()
    train, val = _stores(corpus)
    tr.run(train, val, max_steps=max_steps, log_every=1000)
    return tr


def _params(tr):
    return {k: v.detach().clone() for k, v in tr.raw.state_dict().items()}


def test_resume_is_bitwise_identical_to_uninterrupted_run(corpus_dir, tmp_path):
    straight = _run(corpus_dir, str(tmp_path / "A"), max_steps=10)

    part = str(tmp_path / "B")
    _run(corpus_dir, part, max_steps=4)              # stop at 4, checkpoint written
    resumed = _run(corpus_dir, part, max_steps=10)   # fresh objects, auto-resume

    assert resumed.state.step == 10
    pa, pb = _params(straight), _params(resumed)
    for k in pa:
        assert torch.equal(pa[k], pb[k]), f"parameter {k} differs after resume"
    assert straight.state.tokens_seen == resumed.state.tokens_seen


def test_resume_identical_for_muon_too(corpus_dir, tmp_path):
    kw = dict(optimizer="muon", muon_lr=0.02)
    straight = _run(corpus_dir, str(tmp_path / "A"), max_steps=8, **kw)
    part = str(tmp_path / "B")
    _run(corpus_dir, part, max_steps=3, **kw)
    resumed = _run(corpus_dir, part, max_steps=8, **kw)
    pa, pb = _params(straight), _params(resumed)
    assert all(torch.equal(pa[k], pb[k]) for k in pa)


def test_checkpoint_keeps_only_last_two(corpus_dir, tmp_path):
    out = str(tmp_path / "C")
    tr = Trainer(_mcfg(), _tcfg(out), out, device=torch.device("cpu"))
    tr.build()
    train, val = _stores(corpus_dir)
    for _ in range(4):
        tr.train_step(train)
        tr.save_checkpoint()
    files = sorted(os.listdir(os.path.join(out, "ckpt")))
    assert files == ["ckpt_00000003.pt", "ckpt_00000004.pt"]


def test_overfit_tiny_model_loss_falls(corpus_dir, tmp_path):
    out = str(tmp_path / "O")
    tc = _tcfg(out, total_steps=150, peak_lr=3e-3, warmup_steps=5, micro_batch=4,
               grad_accum=1, seq_len=32)
    tr = Trainer(_mcfg(), tc, out, device=torch.device("cpu"))
    tr.build()
    train, _ = _stores(corpus_dir)
    first = tr.train_step(train)["loss"]
    for _ in range(149):
        last = tr.train_step(train)["loss"]
    assert last < 0.75 * first, f"loss did not fall: {first:.3f} -> {last:.3f}"


def test_nonfinite_gradient_skips_the_step(corpus_dir, tmp_path):
    out = str(tmp_path / "N")
    tc = _tcfg(out)
    tr = Trainer(_mcfg(), tc, out, device=torch.device("cpu"))
    tr.build()
    train, _ = _stores(corpus_dir)
    before = _params(tr)
    # Poison one gradient with inf on the next backward.
    p = next(tr.raw.parameters())
    h = p.register_hook(lambda g: g * float("inf"))
    m = tr.train_step(train)
    h.remove()
    assert m["skipped"] is True
    assert tr.state.skipped_steps == 1
    after = _params(tr)
    assert all(torch.equal(before[k], after[k]) for k in before), "weights moved on a skipped step"
    # and training continues normally afterwards
    m2 = tr.train_step(train)
    assert m2["skipped"] is False and torch.isfinite(torch.tensor(m2["loss"]))


def test_time_budget_stops_and_writes_checkpoint(corpus_dir, tmp_path):
    out = str(tmp_path / "T")
    tr = Trainer(_mcfg(), _tcfg(out, total_steps=10_000), out, device=torch.device("cpu"))
    tr.build()
    train, val = _stores(corpus_dir)
    res = tr.run(train, val, time_budget_s=0.0, log_every=1000)
    assert res["stop_reason"] == "time_budget"
    assert os.path.exists(res["checkpoint"])


def _tensors(o):
    if torch.is_tensor(o):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _tensors(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _tensors(v)


def test_snapshot_is_an_independent_cpu_copy_and_rolls_back(corpus_dir, tmp_path):
    """Regression: a snapshot on the GPU caused an out-of-memory crash on a T4."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = str(tmp_path / "S")
    tr = Trainer(_mcfg(), _tcfg(out), out, device=dev)
    tr.build()
    train, _ = _stores(corpus_dir)
    tr.train_step(train)
    tr._snapshot_state()
    before = _params(tr)
    assert all(t.device.type == "cpu" for t in _tensors(tr._snapshot))
    tr.train_step(train)
    assert any(not torch.equal(before[k], v) for k, v in _params(tr).items())
    tr._rollback()
    assert all(torch.equal(before[k], v) for k, v in _params(tr).items())
    assert tr.train_step(train)["skipped"] is False


def test_failed_upload_does_not_stop_training(corpus_dir, tmp_path, monkeypatch):
    from slm import hub, train as TR
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise OSError("network down")
    monkeypatch.setattr(hub, "upload_file", boom)
    monkeypatch.setattr(hub, "free_deleted_checkpoints", lambda repo: 0)   # no network in tests
    monkeypatch.setattr(TR.time, "sleep", lambda s: None)
    out = str(tmp_path / "U")
    tr = Trainer(_mcfg(), _tcfg(out), out, device=torch.device("cpu"), ckpt_repo="me/x")
    tr.build()
    assert os.path.exists(tr.save_checkpoint()) and len(calls) == 3


def test_restart_keeps_the_original_deadline(tmp_path, monkeypatch):
    from slm import train as TR
    clock = [1000.0]
    monkeypatch.setattr(TR.time, "time", lambda: clock[0])
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-a")
    assert TR._session_start(str(tmp_path), 0) == 1000.0
    clock[0] = 5000.0
    assert TR._session_start(str(tmp_path), 0) == 1000.0   # restart: same launch
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-b")
    assert TR._session_start(str(tmp_path), 0) == 5000.0   # new launch: fresh clock
    clock[0] = 9000.0
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")      # not unique, so never reused
    assert TR._session_start(str(tmp_path), 0) == 9000.0


def test_continuing_a_finished_run_warms_the_lr_up_again(corpus_dir, tmp_path):
    out = str(tmp_path / "run")
    _run(corpus_dir, out, max_steps=12)                  # full schedule: ends with LR ~0
    tr = Trainer(_mcfg(), _tcfg(out, total_steps=30, schedule_start=12), out,
                 device=torch.device("cpu"))
    tr.build()
    assert tr.resume_if_any() and tr.state.step == 12
    train, _ = _stores(corpus_dir)
    mults = [tr.train_step(train)["lr_mult"] for _ in range(18)]
    assert mults[0] == 0.5 and mults[1] == 1.0           # warmup over 2 steps, not a jump
    assert mults[2:14] == [1.0] * 12                     # flat
    assert 0.0 < mults[-1] < 1.0 and mults[-1] < mults[-2]   # decays towards step 30


def test_storage_limit_frees_old_checkpoints_and_retries(corpus_dir, tmp_path, monkeypatch):
    from slm import hub, train as TR
    events = []

    def upload(*a, **k):
        events.append("upload")
        if events.count("upload") == 1:
            raise OSError("Private storage limit reached for user x, please upgrade your plan")
    monkeypatch.setattr(hub, "upload_file", upload)
    monkeypatch.setattr(hub, "prune_checkpoints", lambda repo: events.append("prune"))
    monkeypatch.setattr(hub, "free_deleted_checkpoints", lambda repo: events.append("free") or 0)
    monkeypatch.setattr(TR.time, "sleep", lambda s: None)
    out = str(tmp_path / "S")
    tr = Trainer(_mcfg(), _tcfg(out), out, device=torch.device("cpu"), ckpt_repo="me/x")
    tr.build()
    tr.save_checkpoint()
    assert events == ["upload", "free", "upload", "prune", "free"]
