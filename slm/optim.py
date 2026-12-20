"""Optimizers and the learning-rate schedule.

AdamW is the baseline. Muon is the challenger: it orthogonalises the momentum of
each 2-D hidden matrix with a Newton-Schulz iteration. Embeddings, norms and
other scalars always use AdamW, because Muon's orthogonalisation is only
meaningful for matrices that multiply activations.

The WSD (warmup-stable-decay) schedule keeps the learning rate flat after warmup,
so training can stop at any point and resume later. The final decay is applied
only once the planned horizon `total_steps` is near.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn

from .config import TrainConfig


# --------------------------------------------------------------------------- #
# Learning-rate schedule
# --------------------------------------------------------------------------- #
def wsd_multiplier(step: int, warmup: int, total: int, decay_frac: float) -> float:
    """Multiplier in [0, 1] applied to the peak LR.

    - linear warmup over `warmup` steps
    - flat at 1.0
    - linear decay to 0 over the last `decay_frac * total` steps
    """
    if step < warmup:
        return (step + 1) / max(1, warmup)
    decay_start = int(round(total * (1.0 - decay_frac)))
    if step < decay_start:
        return 1.0
    span = max(1, total - decay_start)
    return max(0.0, (total - step) / span)


# --------------------------------------------------------------------------- #
# Parameter grouping
# --------------------------------------------------------------------------- #
def split_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Return (muon_params, adamw_params).

    Muon gets the 2-D weights inside transformer blocks. Everything else (the
    tied embedding / LM head, norms, QK-norm scales) gets AdamW.
    """
    muon, adam = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_block_matrix = name.startswith("layers.") and p.ndim == 2
        (muon if is_block_matrix else adam).append(p)
    return muon, adam


# --------------------------------------------------------------------------- #
# Muon
# --------------------------------------------------------------------------- #
# Quintic Newton-Schulz coefficients from the Muon reference implementation.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately map G to the nearest semi-orthogonal matrix (U V^T of its SVD).

    Runs in fp32 regardless of input dtype: fp16 NS is not reliably stable on
    T4 (see docs/DESIGN.md), and the matrices are small enough that fp32 is cheap.
    """
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    a, b, c = _NS_COEFFS
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalisation, for 2-D parameters only.

    The update is scaled by sqrt(max(1, rows/cols)) so that tall matrices get the
    same effective step size as square ones.
    """

    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.02,
                 momentum: float = 0.95, nesterov: bool = True,
                 weight_decay: float = 0.0, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(group["momentum"]).add_(g)
                update = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                orth = newton_schulz(update, steps=group["ns_steps"])
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(orth.to(p.dtype), alpha=-group["lr"] * scale)
        return loss


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
class MultiOptimizer:
    """Thin wrapper so the training loop calls one step/zero_grad/state_dict."""

    def __init__(self, optimizers: List[torch.optim.Optimizer]):
        self.optimizers = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for o in self.optimizers:
            o.step()

    def set_lr_multiplier(self, mult: float) -> None:
        """Every group runs at its own base_lr times the schedule multiplier."""
        for g in self.all_param_groups():
            g["lr"] = g["base_lr"] * mult

    def state_dict(self):
        return [o.state_dict() for o in self.optimizers]

    def load_state_dict(self, sds) -> None:
        for o, sd in zip(self.optimizers, sds):
            o.load_state_dict(sd)

    def all_param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]


def build_optimizer(model: nn.Module, tc: TrainConfig) -> MultiOptimizer:
    """AdamW everywhere (baseline), or Muon on block matrices + AdamW elsewhere.

    Each param group records `base_lr`; the schedule multiplies it every step.
    """
    if tc.optimizer == "adamw":
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            (decay if p.ndim >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": tc.weight_decay,
             "lr": tc.peak_lr, "base_lr": tc.peak_lr},
            {"params": no_decay, "weight_decay": 0.0,
             "lr": tc.peak_lr, "base_lr": tc.peak_lr},
        ]
        opt = torch.optim.AdamW(groups, betas=tc.betas, eps=1e-8)
        return MultiOptimizer([opt])
    if tc.optimizer == "muon":
        muon_p, adam_p = split_params(model)
        muon = Muon(muon_p, lr=tc.muon_lr, weight_decay=0.0)
        muon.param_groups[0]["base_lr"] = tc.muon_lr
        adam = torch.optim.AdamW(
            [{"params": adam_p, "weight_decay": 0.0,
              "lr": tc.peak_lr, "base_lr": tc.peak_lr}],
            betas=tc.betas, eps=1e-8)
        return MultiOptimizer([muon, adam])
    raise ValueError(f"unknown optimizer {tc.optimizer!r}")


def finite_grad_norm(params: Iterable[nn.Parameter]) -> float:
    """Global grad norm (inf/nan propagate, so the caller can detect them)."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum())
    return math.sqrt(total) if math.isfinite(total) else float("nan")
