"""Model and run configuration.

One dataclass describes the architecture (ModelConfig); presets name the
three candidate sizes the planner measures. Everything that must survive a
Kaggle session boundary (the resolved config) is written into checkpoints.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict

VOCAB_SIZE = 32768

# Special tokens are fixed so SFT never resizes the embedding matrix.
SPECIAL_TOKENS = [
    "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>",
    "<tools>", "</tools>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
]


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    n_layer: int = 16
    n_embd: int = 768
    n_head: int = 12          # query heads
    n_kv_head: int = 4        # key/value heads (GQA: n_head % n_kv_head == 0)
    head_dim: int = 64        # explicit, never derived, so HF export is exact
    d_ff: int = 2048          # SwiGLU hidden size (~8/3 * n_embd, multiple of 128)
    block_size: int = 1024
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    activation: str = "swiglu"  # "swiglu" | "relu2"
    tie_embeddings: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head (GQA)")
        if self.activation not in ("swiglu", "relu2"):
            raise ValueError(f"unknown activation {self.activation!r}")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def _round128(x: float) -> int:
    return max(128, int(round(x / 128.0)) * 128)


def swiglu_ff(n_embd: int) -> int:
    """SwiGLU hidden size: ~8/3 * d, rounded to a multiple of 128."""
    return _round128(8 * n_embd / 3)


# Three candidates for the planner. Heads/kv-heads follow the spec's GQA
# example (12 q / 4 kv at 125M); the others keep head_dim = 64.
PRESETS: Dict[str, ModelConfig] = {
    "85m": ModelConfig(n_layer=16, n_embd=640, n_head=10, n_kv_head=2, head_dim=64,
                       d_ff=swiglu_ff(640)),
    "125m": ModelConfig(n_layer=16, n_embd=768, n_head=12, n_kv_head=4, head_dim=64,
                        d_ff=swiglu_ff(768)),
    "160m": ModelConfig(n_layer=16, n_embd=896, n_head=14, n_kv_head=2, head_dim=64,
                        d_ff=swiglu_ff(896)),
    # Only for tests and --smoke. Never trained for real.
    "tiny": ModelConfig(vocab_size=512, n_layer=2, n_embd=64, n_head=4, n_kv_head=2,
                        head_dim=16, d_ff=128, block_size=64),
}


def count_params(cfg: ModelConfig) -> int:
    """Closed-form parameter count (tied embeddings counted once).

    tests/test_planner.py checks this against a real instantiated model.
    """
    d, L, hd = cfg.n_embd, cfg.n_layer, cfg.head_dim
    attn = d * cfg.n_head * hd + 2 * d * cfg.n_kv_head * hd + cfg.n_head * hd * d
    attn += 2 * hd  # q_norm, k_norm
    if cfg.activation == "swiglu":
        mlp = 3 * d * cfg.d_ff
    else:
        mlp = 2 * d * cfg.d_ff
    norms = 2 * d
    per_layer = attn + mlp + norms
    emb = cfg.vocab_size * d
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    return L * per_layer + emb + head + d  # + final norm


@dataclass
class TrainConfig:
    seq_len: int = 1024
    micro_batch: int = 8
    grad_accum: int = 8
    peak_lr: float = 6e-4          # AdamW lr for embeddings/norms/scalars
    muon_lr: float = 2e-2          # Muon lr for hidden matrices
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 500
    total_steps: int = 20000       # planned horizon; decay starts at (1 - decay_frac) * total
    decay_frac: float = 0.12       # final linear decay fraction (spec: 10-15%)
    # Step where the LR schedule (warmup, flat, decay) starts. 0 for a fresh run. To keep
    # training a finished (decayed) model, set it to that model's step: the LR warms up
    # again instead of jumping from ~0 straight to the peak.
    schedule_start: int = 0
    optimizer: str = "adamw"       # "adamw" | "muon"
    seed: int = 1337
    ckpt_every_min: float = 20.0
    eval_every: int = 500
    eval_batches: int = 20
    time_budget_hours: float = 11.25
    rollback_factor: float = 3.0   # roll back if loss > factor * running mean
    data_dir: str = "data"
    out_dir: str = "runs/main"
    compile: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**d)


@dataclass
class RunPaths:
    root: str
    ckpt_dir: str = field(init=False)
    log_dir: str = field(init=False)

    def __post_init__(self) -> None:
        import os
        self.ckpt_dir = os.path.join(self.root, "ckpt")
        self.log_dir = os.path.join(self.root, "logs")
