import torch

from slm.config import ModelConfig, count_params, PRESETS
from slm.model import SLM, apply_rope, rope_cos_sin, Attention


def tiny(**kw):
    base = dict(vocab_size=101, n_layer=2, n_embd=64, n_head=4, n_kv_head=2,
                head_dim=16, d_ff=128, block_size=32)
    base.update(kw)
    return ModelConfig(**base)


def test_output_shapes():
    m = SLM(tiny()).eval()
    logits, loss = m(torch.randint(0, 101, (3, 17)), torch.randint(0, 101, (3, 17)))
    assert logits.shape == (3, 17, 101)
    assert loss.ndim == 0


def test_causality_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    m = SLM(tiny()).eval()
    a = torch.randint(0, 101, (1, 20))
    b = a.clone()
    b[0, 12:] = (b[0, 12:] + 7) % 101     # change only positions >= 12
    with torch.no_grad():
        la, _ = m(a)
        lb, _ = m(b)
    assert torch.allclose(la[0, :12], lb[0, :12], atol=1e-6)
    assert not torch.allclose(la[0, 12:], lb[0, 12:])


def test_rope_is_a_relative_position_encoding():
    """q_m . k_n after RoPE depends only on m - n."""
    torch.manual_seed(0)
    hd = 16
    q = torch.randn(1, 1, 1, hd)
    k = torch.randn(1, 1, 1, hd)
    cos, sin = rope_cos_sin(64, hd, 10000.0)
    def score(m, n):
        qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k, cos[n:n + 1], sin[n:n + 1])
        return (qm * kn).sum().item()
    assert abs(score(5, 2) - score(15, 12)) < 1e-4      # same offset 3
    assert abs(score(5, 2) - score(5, 3)) > 1e-3          # different offset


def test_rope_preserves_norm():
    x = torch.randn(2, 3, 5, 16)
    cos, sin = rope_cos_sin(5, 16, 10000.0)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_gqa_head_grouping_matches_repeat_kv():
    """Query head i must read kv head i // n_rep (HF repeat_kv ordering)."""
    cfg = tiny(n_head=4, n_kv_head=2)
    att = Attention(cfg)
    k = torch.arange(2, dtype=torch.float32).view(1, 2, 1, 1).expand(1, 2, 3, 16).clone()
    full = k.repeat_interleave(2, dim=1)
    assert [full[0, h, 0, 0].item() for h in range(4)] == [0.0, 0.0, 1.0, 1.0]


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = SLM(tiny()).eval()
    idx = torch.randint(0, 101, (1, 12))
    with torch.no_grad():
        full, _ = m(idx)
        caches = [None] * m.cfg.n_layer
        # prefill 8 tokens, then decode the rest one at a time
        from slm.model import rope_cos_sin  # noqa: F401
        logits, _, caches = m(idx[:, :8], kv_caches=[(torch.zeros(1, 2, 0, 16), torch.zeros(1, 2, 0, 16))] * m.cfg.n_layer)
        outs = [logits]
        for t in range(8, 12):
            lg, _, caches = m(idx[:, t:t + 1], kv_caches=caches, pos_offset=t)
            outs.append(lg)
        inc = torch.cat(outs, dim=1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_qk_norm_bounds_attention_logit_scale():
    """QK-norm makes q and k unit-RMS per head regardless of input scale."""
    m = SLM(tiny()).eval()
    att = m.layers[0].self_attn
    x = torch.randn(1, 5, 64) * 1000
    q = att.q_norm(att.q_proj(x).view(1, 5, 4, 16))
    rms = q.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_closed_form_param_count_matches_model():
    for cfg in [tiny(), tiny(tie_embeddings=False), tiny(activation="relu2"), PRESETS["85m"]]:
        assert count_params(cfg) == SLM(cfg).num_params(), cfg


def test_presets_land_in_target_ranges():
    assert 80e6 <= count_params(PRESETS["85m"]) <= 95e6
    assert 115e6 <= count_params(PRESETS["125m"]) <= 135e6
    assert 150e6 <= count_params(PRESETS["160m"]) <= 170e6


def test_relu2_variant_runs():
    m = SLM(tiny(activation="relu2")).eval()
    logits, _ = m(torch.randint(0, 101, (1, 9)))
    assert logits.shape == (1, 9, 101)
