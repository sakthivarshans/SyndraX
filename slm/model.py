"""A Qwen3-style decoder-only transformer, written from scratch in plain PyTorch.

Architecture (one block, pre-norm):

    x = x + Attn(RMSNorm(x))        Attn: GQA + RoPE + QK-norm
    x = x + MLP(RMSNorm(x))         MLP:  SwiGLU (default) or ReLU^2

Design notes for learners
-------------------------
* RMSNorm: normalise by root-mean-square instead of mean/variance. No bias,
  no mean subtraction. We compute the statistic in fp32, because squaring
  activations in fp16 overflows.
* RoPE: rotate pairs of query/key channels by a position-dependent angle.
  Relative position then appears in the q.k dot product with no learned
  position table. We use the "rotate_half" (non-interleaved) layout, which is
  what Qwen/Llama checkpoints use, so weights export directly.
* GQA: many query heads share fewer key/value heads. This shrinks the KV
  cache at inference time, which is what limits long-context decoding.
* QK-norm: RMSNorm on each query and key head before RoPE. It bounds the
  attention logits, which is what keeps fp16 attention stable on a T4.
* SwiGLU: down(silu(gate(x)) * up(x)). The gate learns which features pass.
* Tied embeddings: the input embedding and the output projection share one
  matrix. This saves vocab*d parameters, which matters a lot at 32k vocab.

Everything here is verified against transformers' Qwen3ForCausalLM in
tests/test_hf_equivalence.py.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight, computed in fp32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x32 = x.float()  # squares can overflow fp16; do the statistic in fp32
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * inv_rms).to(in_dtype) * self.weight.to(in_dtype)


def rope_cos_sin(seq_len: int, head_dim: int, theta: float,
                 device=None, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cos/sin tables of shape (seq_len, head_dim) for rotate_half RoPE.

    Frequency for channel pair i is theta^(-2i/head_dim). Each pair's angle is
    duplicated into both halves because rotate_half pairs channel i with i+d/2.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device,
                                              dtype=torch.float32) / head_dim))
    t = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)              # (T, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)       # (T, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map (x1, x2) -> (-x2, x1) across the two halves of the last dim."""
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, hd). cos/sin: (T, hd). Rotation keeps each pair's norm."""
    return (x * cos) + (rotate_half(x) * sin)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv = cfg.n_kv_head
        self.hd = cfg.head_dim
        self.rope_theta = cfg.rope_theta
        self.n_rep = cfg.n_head // cfg.n_kv_head   # query heads per kv head
        # No biases anywhere (Qwen3 convention).
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.hd, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.hd, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * self.hd, cfg.n_embd, bias=False)
        # QK-norm: one RMSNorm of size head_dim, shared across the heads.
        self.q_norm = RMSNorm(self.hd, cfg.rms_eps)
        self.k_norm = RMSNorm(self.hd, cfg.rms_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)

        # Normalise per head BEFORE rotary, as in Qwen3.
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        new_cache = None
        if kv_cache is not None:          # incremental decoding (T is usually 1)
            pk, pv = kv_cache
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            new_cache = (k, v)

        # GQA: expand each kv head to its n_rep query heads. Query head i uses
        # kv head i // n_rep, which matches HF's repeat_kv ordering.
        k_full = k.repeat_interleave(self.n_rep, dim=1)
        v_full = v.repeat_interleave(self.n_rep, dim=1)

        # is_causal masks the future. With a KV cache of length S > T we must
        # not use is_causal (the mask would be top-left aligned), so pass the
        # explicit mask in that case.
        if kv_cache is None or T == k.shape[2]:
            y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        else:
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            y = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.hd)
        return self.o_proj(y), new_cache


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.kind = cfg.activation
        if self.kind == "swiglu":
            self.gate_proj = nn.Linear(cfg.n_embd, cfg.d_ff, bias=False)
            self.up_proj = nn.Linear(cfg.n_embd, cfg.d_ff, bias=False)
        else:  # relu2: no gate, so it uses fewer matmuls per token
            self.up_proj = nn.Linear(cfg.n_embd, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        h = F.relu(self.up_proj(x))
        return self.down_proj(h * h)  # squared ReLU


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        a, new_cache = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        x = x + a
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_cache


class SLM(nn.Module):
    """The full model. Parameter names mirror Qwen3ForCausalLM so the export
    in slm/export.py is a plain rename of the top-level prefix."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight  # one shared matrix
        self.apply(self._init)
        # Residual-branch output projections get a depth-scaled init so the
        # variance of the residual stream does not grow with depth (GPT-2 trick).
        scale = 1.0 / math.sqrt(2 * cfg.n_layer)
        for blk in self.layers:
            blk.self_attn.o_proj.weight.data.mul_(scale)
            blk.mlp.down_proj.weight.data.mul_(scale)

    def _init(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def num_params(self) -> int:
        seen, n = set(), 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += p.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                kv_caches=None, pos_offset: int = 0):
        """idx: (B, T) token ids. Returns (logits, loss).

        If targets is given, loss is the mean next-token cross entropy over
        positions whose target is not -100 (use -100 to mask e.g. user tokens).
        """
        B, T = idx.shape
        if pos_offset + T > self.cfg.block_size and kv_caches is None:
            raise ValueError(f"sequence {T} exceeds block_size {self.cfg.block_size}")
        cos, sin = rope_cos_sin(pos_offset + T, self.cfg.head_dim,
                                self.cfg.rope_theta, device=idx.device)
        cos, sin = cos[pos_offset:], sin[pos_offset:]
        x = self.embed_tokens(idx)
        new_caches = [] if kv_caches is not None else None
        for i, blk in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, nc = blk(x, cos, sin, cache)
            if new_caches is not None:
                new_caches.append(nc)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        if kv_caches is not None:
            return logits, loss, new_caches
        return logits, loss
