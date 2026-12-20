"""The custom model must produce the same logits as transformers' Qwen3ForCausalLM.

Run in fp32 with eager attention, so the only differences are float rounding.
"""
import pytest
import torch

from slm.config import ModelConfig, PRESETS
from slm.export import build_hf_model
from slm.model import SLM


def _cfg(**kw):
    base = dict(vocab_size=300, n_layer=2, n_embd=64, n_head=4, n_kv_head=2,
                head_dim=16, d_ff=128, block_size=64, rope_theta=10000.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("tie", [True, False])
def test_logits_match_hf_qwen3(tie):
    torch.manual_seed(0)
    cfg = _cfg(tie_embeddings=tie)
    model = SLM(cfg).eval()
    # Non-trivial norm weights so a missing norm would show up.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n:
                p.uniform_(0.5, 1.5)
    hf = build_hf_model(model, bos_id=0, eos_id=1).float().eval()
    assert hf.config.head_dim == cfg.head_dim
    idx = torch.randint(0, cfg.vocab_size, (2, 23))
    with torch.no_grad():
        ours, _ = model(idx)
        theirs = hf(input_ids=idx).logits
    diff = (ours - theirs).abs().max().item()
    assert diff < 1e-3, f"max abs diff {diff}"


def test_hf_config_is_qwen3_with_explicit_head_dim():
    model = SLM(_cfg())
    hf = build_hf_model(model, 0, 1)
    assert type(hf).__name__ == "Qwen3ForCausalLM"
    assert hf.config.attention_bias is False
    assert hf.config.rope_parameters["rope_theta"] == 10000.0


def test_relu2_model_refuses_export():
    with pytest.raises(ValueError):
        build_hf_model(SLM(_cfg(activation="relu2")), 0, 1)
