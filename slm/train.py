"""Resumable pretraining loop.

Guarantees (each covered by a test in tests/test_resume.py):

* A checkpoint holds everything the next step depends on: model, optimizer,
  grad scaler, step, data offset, token count, RNG state and the loss EMA.
  Batches come from a pure function of the global index, so no data-loader
  state needs saving.
* Re-running with the same out_dir auto-resumes from the newest checkpoint.
  Running N steps straight through and running k steps, checkpointing,
  rebuilding everything from scratch, then running the remaining N-k steps
  give identical parameters on CPU fp32.
* fp16 on CUDA uses autocast + GradScaler. On CPU we run fp32 and the scaler is
  disabled. bf16 is never used: T4 (sm_75) has no bf16.
* Non-finite gradients skip the optimizer step. A loss spike above
  rollback_factor x its running mean restores the last good in-memory snapshot
  and advances the data offset, so the offending batch is not replayed.
* The loop stops cleanly before the wall-clock budget and always writes a
  final checkpoint.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import datetime
import glob
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch

from .config import ModelConfig, TrainConfig
from .data import TokenStore, get_batch
from .model import SLM
from .optim import MultiOptimizer, build_optimizer, finite_grad_norm, wsd_multiplier

CKPT_KEEP = 2
VAL_SEED_OFFSET = 10 ** 9   # validation batches use indices far from training ones

# Approximate dense fp16 tensor-core peaks (TFLOPS) for the MFU column.
# These are nominal vendor numbers, not measurements.
PEAK_TFLOPS_FP16 = {"Tesla T4": 65.0, "RTX 3050": 9.1}


def _to_cpu(obj):
    """Copy a nested state dict to host RAM (always a copy, never a view)."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _device() -> torch.device:
    if os.environ.get("SLM_FORCE_CPU") == "1":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def peak_tflops(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device)
    for key, val in PEAK_TFLOPS_FP16.items():
        if key in name:
            return val
    return None


@dataclass
class RunState:
    step: int = 0
    data_offset: int = 0
    tokens_seen: int = 0
    skipped_steps: int = 0
    rollbacks: int = 0
    loss_ema: Optional[float] = None
    elapsed_s: float = 0.0          # training wall time accumulated across sessions


@dataclass
class Trainer:
    mcfg: ModelConfig
    tcfg: TrainConfig
    out_dir: str
    device: torch.device = field(default_factory=_device)
    model: SLM = field(init=False)
    opt: MultiOptimizer = field(init=False)
    scaler: torch.amp.GradScaler = field(init=False)
    state: RunState = field(default_factory=RunState)
    world: int = 1
    rank: int = 0
    ckpt_repo: Optional[str] = None   # private Hub model repo for checkpoints

    def __post_init__(self) -> None:
        self.amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.ckpt_dir = os.path.join(self.out_dir, "ckpt")
        self.log_dir = os.path.join(self.out_dir, "logs")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Construction and checkpoints
    # ------------------------------------------------------------------ #
    def build(self) -> None:
        torch.manual_seed(self.tcfg.seed)
        self.model = SLM(self.mcfg).to(self.device)
        # `raw` is the unwrapped module. Checkpoints always use it, so keys
        # never gain a "module." prefix under DDP.
        self.raw = self.model
        self.opt = build_optimizer(self.model, self.tcfg)
        self._compiled = None
        self._use_compile = self.tcfg.compile and self.amp
        self._snapshot: Optional[dict] = None

    def _forward_model(self):
        """The model used for forward passes. torch.compile is tried lazily and
        falls back to eager on the first failure (compile errors surface on the
        first call, not inside torch.compile())."""
        if self._use_compile:
            if self._compiled is None:
                self._compiled = torch.compile(self.model)
            return self._compiled
        return self.model

    def _latest_ckpt(self) -> Optional[str]:
        files = sorted(glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")))
        return files[-1] if files else None

    def save_checkpoint(self) -> str:
        if self.rank != 0:
            return ""
        payload = {
            "model": self.raw.state_dict(),
            "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
            "state": self.state.__dict__.copy(),
            "rng_cpu": torch.get_rng_state(),
            "mcfg": self.mcfg.to_dict(),
            "tcfg": self.tcfg.to_dict(),
        }
        path = os.path.join(self.ckpt_dir, f"ckpt_{self.state.step:08d}.pt")
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        for old in sorted(glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")))[:-CKPT_KEEP]:
            os.remove(old)
        if self.ckpt_repo:
            self._upload_checkpoint(path)
        return path

    def _upload_checkpoint(self, path: str, attempts: int = 3) -> bool:
        """Upload, then prune older Hub copies and free their storage. A Hub failure
        never stops training: the local file is safe and the next checkpoint uploads again."""
        from . import hub
        for i in range(1, attempts + 1):
            try:
                hub.upload_file(path, f"ckpt/{os.path.basename(path)}", self.ckpt_repo,
                                hub.CKPT_REPO_TYPE, message=f"checkpoint step {self.state.step}")
                print(f"[hub] uploaded {os.path.basename(path)}", flush=True)
                break
            except Exception as e:
                print(f"[hub] WARNING: upload attempt {i}/{attempts} failed: {e!s:.300}", flush=True)
                if "storage limit" in str(e).lower():
                    _free_hub_storage(self.ckpt_repo)    # then retry
                if i == attempts:
                    return False
                time.sleep(5 * i)
        try:
            hub.prune_checkpoints(self.ckpt_repo)
        except Exception as e:
            print(f"[hub] WARNING: could not prune old checkpoints: {e!s:.300}", flush=True)
        _free_hub_storage(self.ckpt_repo)
        return True

    # ------------------------------------------------------------------ #
    # Cross-process agreement (no-ops with one process)
    # ------------------------------------------------------------------ #
    def _mean_across_ranks(self, value: float) -> float:
        """Every rank gets the same loss, so skip and rollback decisions agree."""
        if self.world == 1:
            return value
        import torch.distributed as dist
        x = torch.tensor([value], dtype=torch.float32, device=self.device)
        dist.all_reduce(x)
        return float(x.item()) / self.world

    def _rank0_decides(self, *flags: bool) -> list:
        """Clocks differ between processes, so rank 0 decides when to save or stop."""
        if self.world == 1:
            return list(flags)
        import torch.distributed as dist
        x = torch.tensor([int(f) for f in flags], device=self.device)
        dist.broadcast(x, src=0)
        return [bool(v) for v in x.tolist()]

    def load_checkpoint(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck["mcfg"] != self.mcfg.to_dict():
            raise RuntimeError("checkpoint model config differs from the requested one")
        self.raw.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.scaler.load_state_dict(ck["scaler"])
        self.state = RunState(**ck["state"])
        # map_location moved every tensor to the GPU; the CPU RNG state must stay on CPU.
        torch.set_rng_state(ck["rng_cpu"].cpu())

    def resume_if_any(self) -> bool:
        latest = self._latest_ckpt()
        if latest:
            self.load_checkpoint(latest)
            return True
        return False

    def _snapshot_state(self) -> None:
        """Last-good copy in HOST RAM, used only for loss-spike rollback.

        It must not live on the GPU: for 125M the optimizer state is ~0.94 GiB, and
        replacing a GPU copy briefly needs two of them. That caused a T4 OOM.
        """
        self._snapshot = {
            "model": _to_cpu(self.raw.state_dict()),
            "opt": _to_cpu(self.opt.state_dict()),
            "step": self.state.step,
            "tokens": self.state.tokens_seen,
        }

    def _rollback(self) -> None:
        snap = self._snapshot
        self.raw.load_state_dict({k: v.to(self.device) for k, v in snap["model"].items()})
        self.opt.load_state_dict(snap["opt"])
        self.state.step = snap["step"]
        self.state.tokens_seen = snap["tokens"]
        self.state.data_offset += 1      # never replay the batch that spiked
        self.state.rollbacks += 1
        self.state.loss_ema = None

    # ------------------------------------------------------------------ #
    # Data and evaluation
    # ------------------------------------------------------------------ #
    def _batch_index_base(self, step: int) -> int:
        """First global micro-batch index for `step` on this rank."""
        accum = self.tcfg.grad_accum
        return (step + self.state.data_offset) * accum * self.world

    def _to_device(self, x: np.ndarray, y: np.ndarray):
        xt = torch.from_numpy(x).to(self.device, non_blocking=True)
        yt = torch.from_numpy(y).to(self.device, non_blocking=True)
        return xt, yt

    @torch.no_grad()
    def evaluate(self, val_stores: Dict[str, TokenStore]) -> Dict[str, float]:
        """Mean loss per validation source over a fixed set of batches."""
        self.model.eval()
        out: Dict[str, float] = {}
        for name, store in val_stores.items():
            losses = []
            for i in range(self.tcfg.eval_batches):
                gidx = VAL_SEED_OFFSET + i
                x, y = get_batch(store, self.tcfg.seed, gidx,
                                 self.tcfg.micro_batch, self.tcfg.seq_len)
                xt, yt = self._to_device(x, y)
                with self._autocast():
                    _, loss = self.model(xt, yt)
                losses.append(float(loss))
            out[name] = float(np.mean(losses))
        self.model.train()
        if out:
            out["mean"] = float(np.mean(list(out.values())))
        return out

    def _autocast(self):
        if self.amp:
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ #
    # One optimisation step
    # ------------------------------------------------------------------ #
    def train_step(self, train_store: TokenStore) -> dict:
        tc = self.tcfg
        step = self.state.step
        mult = wsd_multiplier(max(0, step - tc.schedule_start), tc.warmup_steps,
                              tc.total_steps - tc.schedule_start, tc.decay_frac)
        self.opt.set_lr_multiplier(mult)
        self.opt.zero_grad(set_to_none=True)

        base = self._batch_index_base(step)
        total_loss = 0.0
        for micro in range(tc.grad_accum):
            gidx = base + micro * self.world + self.rank
            x, y = get_batch(train_store, tc.seed, gidx, tc.micro_batch, tc.seq_len)
            xt, yt = self._to_device(x, y)
            sync_ctx = contextlib.nullcontext()
            if self.world > 1 and micro < tc.grad_accum - 1:
                sync_ctx = self.model.no_sync()  # DDP: sync only on the last micro-step
            with sync_ctx:
                with self._autocast():
                    _, loss = self._run_forward(xt, yt)
                loss = loss / tc.grad_accum
                self.scaler.scale(loss).backward()
            total_loss += loss.item() * tc.grad_accum
        loss_val = self._mean_across_ranks(total_loss / tc.grad_accum)

        # Unscale, then decide. A non-finite grad skips this step, and the
        # GradScaler lowers its scale on fp16 overflow.
        grad_norm = float("nan")
        skipped = False
        if self.amp:
            for o in self.opt.optimizers:
                self.scaler.unscale_(o)
        gn = finite_grad_norm(self.model.parameters())
        if not math.isfinite(gn) or not math.isfinite(loss_val):
            skipped = True
            self.state.skipped_steps += 1
            self.opt.zero_grad(set_to_none=True)
            self.scaler.update()
        else:
            grad_norm = gn
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
            for o in self.opt.optimizers:
                self.scaler.step(o)
            self.scaler.update()

        self.state.step += 1
        self.state.tokens_seen += tc.micro_batch * tc.grad_accum * self.world * tc.seq_len
        return {"loss": loss_val, "grad_norm": grad_norm, "lr_mult": mult, "skipped": skipped}

    def _run_forward(self, xt, yt):
        if self._use_compile:
            try:
                return self._forward_model()(xt, yt)
            except Exception as e:  # torch.compile failed lazily: fall back for good
                warnings.warn(f"torch.compile failed, falling back to eager: {e!s:.200}")
                self._use_compile = False
        return self.model(xt, yt)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self, train_store: TokenStore, val_stores: Dict[str, TokenStore],
            max_steps: Optional[int] = None,
            time_budget_s: Optional[float] = None,
            log_every: int = 10, session_start: Optional[float] = None) -> dict:
        tc = self.tcfg
        target = max_steps if max_steps is not None else tc.total_steps
        t_session = session_start if session_start is not None else time.time()
        last_ckpt = time.time()
        tokens_this_session = 0
        csv_path = os.path.join(self.log_dir, "metrics.csv")
        new_csv = not os.path.exists(csv_path)
        csv_f = open(csv_path, "a", newline="", encoding="utf-8")
        writer = csv.writer(csv_f)
        if new_csv:
            writer.writerow(["step", "tokens", "loss", "val_loss", "lr_mult", "grad_norm",
                             "tok_per_s", "mfu", "eta_h", "skipped", "rollbacks"])
        tb = _tensorboard_writer(self.log_dir)
        stop_reason = "target_reached"
        last_metrics: dict = {}
        self.model.train()
        if self._snapshot is None:           # first good state for rollback
            self._snapshot_state()
        try:
            while self.state.step < target:
                t0 = time.time()
                m = self.train_step(train_store)
                dt = max(time.time() - t0, 1e-6)
                tokens_this_session += tc.micro_batch * tc.grad_accum * self.world * tc.seq_len
                tok_s = tc.micro_batch * tc.grad_accum * self.world * tc.seq_len / dt
                self.state.elapsed_s += dt

                # Loss spike check (after the EMA has warmed up).
                if self.state.loss_ema is not None and self._snapshot is not None \
                        and m["loss"] > tc.rollback_factor * self.state.loss_ema \
                        and self.state.step > 50:
                    self._rollback()
                    continue
                if not m["skipped"]:
                    ema = self.state.loss_ema
                    self.state.loss_ema = m["loss"] if ema is None else 0.98 * ema + 0.02 * m["loss"]

                step = self.state.step
                val = None
                if step % tc.eval_every == 0 or step == target:
                    val = self.evaluate(val_stores)
                    last_metrics["val"] = val
                if step % log_every == 0 or val is not None:
                    mfu = _mfu(self.mcfg, tok_s, self.device, self.amp)
                    remaining = max(0, target - step)
                    eta_h = remaining * dt / 3600.0
                    row = [step, self.state.tokens_seen, round(m["loss"], 5),
                           round(val["mean"], 5) if val else "", round(m["lr_mult"], 4),
                           round(m["grad_norm"], 4) if math.isfinite(m["grad_norm"]) else "",
                           round(tok_s, 1), round(mfu, 4) if mfu is not None else "",
                           round(eta_h, 3), self.state.skipped_steps, self.state.rollbacks]
                    writer.writerow(row)
                    csv_f.flush()
                    if tb is not None:
                        tb.add_scalar("train/loss", m["loss"], step)
                        tb.add_scalar("train/tok_per_s", tok_s, step)
                        if val:
                            tb.add_scalar("val/loss", val["mean"], step)
                    if self.rank == 0:
                        print(f"step {step} loss {m['loss']:.4f} lr {m['lr_mult']:.3f} "
                              f"tok/s {tok_s:,.0f} eta {eta_h:.2f}h"
                              + (f" val {val['mean']:.4f}" if val else ""), flush=True)

                now = time.time()
                want_ckpt, want_stop = self._rank0_decides(
                    now - last_ckpt >= tc.ckpt_every_min * 60,
                    time_budget_s is not None and now - t_session >= time_budget_s)
                if want_stop:            # the exit path below saves the final checkpoint
                    stop_reason = "time_budget"
                    break
                if want_ckpt:
                    self._snapshot_state()
                    self.save_checkpoint()
                    last_ckpt = now
        finally:
            csv_f.close()
            if tb is not None:
                tb.close()

        final_val = self.evaluate(val_stores) if val_stores else {}
        ckpt = self.save_checkpoint()
        return {"step": self.state.step, "stop_reason": stop_reason, "checkpoint": ckpt,
                "tokens_seen": self.state.tokens_seen, "val": final_val,
                "skipped_steps": self.state.skipped_steps, "rollbacks": self.state.rollbacks,
                "tokens_this_session": tokens_this_session}


def _tensorboard_writer(log_dir: str):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir)
    except Exception:
        return None


def _mfu(mcfg: ModelConfig, tok_s: float, device: torch.device, amp: bool) -> Optional[float]:
    """Model FLOPs utilisation: achieved FLOPs / nominal fp16 peak.

    flops/token ~= 6 N (weights, fwd+bwd) + 12 L d T (attention scores).
    """
    peak = peak_tflops(device)
    if peak is None:
        return None
    from .config import count_params
    n = count_params(mcfg)
    flops_tok = 6 * n + 12 * mcfg.n_layer * mcfg.n_embd * mcfg.block_size
    return tok_s * flops_tok / (peak * 1e12)


def _session_start(out_dir: str, rank: int) -> float:
    """Start time of this torchrun launch. It survives torchrun restarts, so a
    restarted run keeps the original deadline instead of getting a new budget."""
    run_id = os.environ.get("TORCHELASTIC_RUN_ID")
    # "none" is torchrun's default id without --standalone; it is not unique per launch.
    if not run_id or run_id == "none" or rank != 0:   # only rank 0's clock is used
        return time.time()
    path = os.path.join(out_dir, "session_start.json")
    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved["run_id"] == run_id:
            return float(saved["start"])
    except (OSError, ValueError, KeyError):
        pass
    now = time.time()
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "start": now}, f)
    return now


def _free_hub_storage(ckpt_repo: str) -> None:
    """Free the storage held by pruned checkpoints. Never raises."""
    from . import hub
    try:
        freed = hub.free_deleted_checkpoints(ckpt_repo)
        if freed:
            print(f"[hub] freed {freed / 1e9:.1f} GB of old checkpoint copies", flush=True)
    except Exception as e:
        print(f"[hub] WARNING: could not free old checkpoint storage: {e!s:.300}", flush=True)


def _pull_from_hub(out_dir: str, data_dir: str, data_repo: Optional[str],
                   ckpt_repo: Optional[str]) -> None:
    """Fetch missing shards and, if there is no local checkpoint, the newest one."""
    from . import hub
    from .data import shards_for

    if ckpt_repo:
        hub.ensure_private(ckpt_repo, hub.CKPT_REPO_TYPE)
        _free_hub_storage(ckpt_repo)     # earlier sessions may have filled the storage
    if data_repo:
        hub.ensure_private(data_repo, hub.DATA_REPO_TYPE)
        if not shards_for(data_dir, "train"):
            hub.download_patterns(data_repo, hub.DATA_REPO_TYPE, data_dir,
                                  ["manifest.json", "*.bin", "train/*.bin", "tokenizer/*"])
    dst_dir = os.path.join(out_dir, "ckpt")
    if ckpt_repo and not glob.glob(os.path.join(dst_dir, "ckpt_*.pt")):
        latest = hub.latest_checkpoint_on_hub(ckpt_repo)
        if latest:
            print(f"[hub] resuming: downloading {latest}", flush=True)
            tmp = os.path.join(out_dir, "_hub")
            hub.download_file(ckpt_repo, hub.CKPT_REPO_TYPE, latest, tmp)
            os.makedirs(dst_dir, exist_ok=True)
            os.replace(os.path.join(tmp, latest), os.path.join(dst_dir, os.path.basename(latest)))


def train_entry(mcfg: ModelConfig, tcfg: TrainConfig, train_dir: str, val_dir: str,
                time_budget_hours: Optional[float] = None,
                max_steps: Optional[int] = None,
                data_repo: Optional[str] = None, ckpt_repo: Optional[str] = None) -> dict:
    """Build everything from scratch (or resume), then run.

    With ckpt_repo set, a fresh session first downloads the newest checkpoint
    from the Hub (if there is no local one), so training resumes across commits.
    With data_repo set, missing data shards are downloaded first.
    """
    from .data import shards_for as _shards

    device = _device()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        import torch.distributed as dist
        if device.type == "cuda":
            local = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local)
            device = torch.device("cuda", local)
        # Long timeout: other ranks wait while rank 0 downloads or uploads.
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                timeout=datetime.timedelta(hours=1))
    session_start = _session_start(tcfg.out_dir, rank)
    if rank == 0:                        # one downloader: ranks share the same disk
        _pull_from_hub(tcfg.out_dir, train_dir, data_repo, ckpt_repo)
    if world > 1:
        dist.barrier()

    trainer = Trainer(mcfg, tcfg, tcfg.out_dir, device=device, world=world, rank=rank,
                      ckpt_repo=ckpt_repo if rank == 0 else None)
    trainer.build()
    resumed = trainer.resume_if_any()
    if rank == 0:
        print(f"device={device} world={world} resumed={resumed} step={trainer.state.step}",
              flush=True)
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        trainer.model = DDP(trainer.model, device_ids=[device.index] if device.type == "cuda" else None)

    train_store = TokenStore(_shards(train_dir, "train"))
    val_stores = {}
    for p in _shards(val_dir, "val"):
        name = os.path.basename(p).replace("val_", "").replace(".bin", "")
        val_stores[name] = TokenStore([p])
    budget = time_budget_hours * 3600 if time_budget_hours else None
    summary = trainer.run(train_store, val_stores, max_steps=max_steps, time_budget_s=budget,
                          session_start=session_start)
    summary["resumed"] = resumed
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return summary
