"""Auto-sizing: measure throughput, then pick a model size and token budget.

Two parts, deliberately separated:

* `choose_plan` is pure arithmetic on measured tokens/s, so it is unit-tested.
* `measure` runs real forward/backward steps on random token ids (speed does not
  depend on token values) for a fixed number of seconds per candidate.

Budget rule: with aggregate throughput `tps` and `gpu_hours` available, the
token budget can be at most D_max = tps * 3600 * gpu_hours. Each candidate N gets
D = min(ratio_max * N, D_max), and it is feasible if D / N >= ratio_min (20).
We choose the largest feasible N, then the largest feasible D. Compute is
approximately 6 * N * D FLOPs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import torch

from .config import ModelConfig, PRESETS, count_params


@dataclass
class Candidate:
    name: str
    n_params: int
    tok_per_s: Optional[float] = None   # aggregate over all GPUs
    mfu: Optional[float] = None


@dataclass
class Plan:
    name: str
    n_params: int
    tokens: int
    tokens_per_param: float
    gpu_hours: float
    tok_per_s: float
    train_flops: float


def choose_plan(cands: List[Candidate], gpu_hours: float,
                ratio_min: float = 20.0, ratio_max: float = 40.0,
                tokens_override: Optional[int] = None,
                model_override: Optional[str] = None) -> Plan:
    """Pick a candidate and token budget. Raises if nothing is feasible."""
    if model_override is not None:
        chosen = [c for c in cands if c.name == model_override]
        if not chosen:
            raise ValueError(f"unknown model {model_override!r}")
        pool = chosen
    else:
        pool = cands
    feasible = []
    for c in pool:
        if not c.tok_per_s:
            continue
        d_max = c.tok_per_s * 3600.0 * gpu_hours
        if tokens_override is not None:
            d = float(tokens_override)
        else:
            d = min(ratio_max * c.n_params, d_max)
        ratio = d / c.n_params
        if ratio >= ratio_min or tokens_override is not None:
            feasible.append((c, int(d), ratio))
    if not feasible:
        raise RuntimeError("no candidate reaches the minimum tokens/param ratio in this budget")
    # Largest model first; among equal sizes, the one with the most tokens.
    feasible.sort(key=lambda t: (t[0].n_params, t[1]), reverse=True)
    c, d, ratio = feasible[0]
    gh = d / (c.tok_per_s * 3600.0)
    return Plan(name=c.name, n_params=c.n_params, tokens=d, tokens_per_param=ratio,
                gpu_hours=gh, tok_per_s=c.tok_per_s, train_flops=6.0 * c.n_params * d)


def format_table(cands: List[Candidate], gpu_hours: float, ratio_min: float = 20.0,
                 ratio_max: float = 40.0) -> str:
    rows = ["| model | params | tok/s (aggregate) | MFU | token budget | tok/param | GPU-h |",
            "|---|---|---|---|---|---|---|"]
    for c in cands:
        if not c.tok_per_s:
            rows.append(f"| {c.name} | {c.n_params/1e6:.0f}M | not measured | - | - | - | - |")
            continue
        d = min(ratio_max * c.n_params, c.tok_per_s * 3600.0 * gpu_hours)
        rows.append("| {} | {:.0f}M | {:,.0f} | {} | {:,.2e} | {:.1f} | {:.1f} |".format(
            c.name, c.n_params / 1e6, c.tok_per_s,
            f"{c.mfu*100:.1f}%" if c.mfu else "n/a", d, d / c.n_params,
            d / (c.tok_per_s * 3600.0)))
    return "\n".join(rows)


def measure(mcfg: ModelConfig, seconds: float, micro_batch: int, seq_len: int,
            device: torch.device, amp: bool) -> Dict[str, float]:
    """Time real fwd+bwd steps for `seconds` and return tokens/s (one device)."""
    from .model import SLM
    from .train import peak_tflops, _mfu  # reuse the same MFU definition

    model = SLM(mcfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    idx = torch.randint(0, mcfg.vocab_size, (micro_batch, seq_len), device=device)
    tgt = torch.randint(0, mcfg.vocab_size, (micro_batch, seq_len), device=device)

    def one():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            _, loss = model(idx, tgt)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):                # warmup (cuDNN/allocator)
        one()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    steps, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        one()
        steps += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.time() - t0
    tok_s = steps * micro_batch * seq_len / dt
    out = {"tok_per_s": tok_s, "steps": steps, "seconds": dt,
           "mfu": _mfu(mcfg, tok_s, device, amp),
           "peak_mem_gb": (torch.cuda.max_memory_allocated(device) / 2**30
                           if device.type == "cuda" else None),
           "params": count_params(mcfg)}
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_measurements(names: List[str], seconds: float, micro_batch: int, seq_len: int,
                     gpus: int = 1) -> List[Candidate]:
    """Measure each named preset on this machine. tok/s is scaled by `gpus` (ideal DDP).

    The scaling is an assumption, not a measurement: with 2 real GPUs, measure
    with torchrun instead when accuracy matters. The notebook prints both.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    res: List[Candidate] = []
    for name in names:
        cfg = PRESETS[name]
        try:
            r = measure(cfg, seconds, micro_batch, seq_len, device, amp)
            res.append(Candidate(name, r["params"], r["tok_per_s"] * gpus, r["mfu"]))
        except RuntimeError as e:          # e.g. CUDA OOM on a 4 GB card
            print(f"[planner] {name}: measurement failed ({str(e)[:120]})")
            res.append(Candidate(name, count_params(cfg), None, None))
    return res
