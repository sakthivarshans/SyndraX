import torch

from slm.config import TrainConfig
from slm.optim import Muon, newton_schulz, wsd_multiplier, build_optimizer
from slm.config import ModelConfig
from slm.model import SLM


def test_wsd_schedule_shape():
    total, warm, dec = 1000, 100, 0.12
    assert wsd_multiplier(0, warm, total, dec) == 0.01          # first warmup step
    assert wsd_multiplier(99, warm, total, dec) == 1.0
    assert wsd_multiplier(500, warm, total, dec) == 1.0         # stable plateau
    assert wsd_multiplier(880, warm, total, dec) == 1.0         # decay starts at 880
    assert abs(wsd_multiplier(940, warm, total, dec) - 0.5) < 1e-9
    assert wsd_multiplier(1000, warm, total, dec) == 0.0


def test_newton_schulz_pushes_singular_values_toward_one():
    torch.manual_seed(0)
    G = torch.randn(64, 32)
    X = newton_schulz(G, steps=5)
    s = torch.linalg.svdvals(X)
    assert s.min() > 0.5 and s.max() < 1.5, s


def test_newton_schulz_handles_wide_and_tall():
    for shape in [(32, 64), (64, 32)]:
        X = newton_schulz(torch.randn(*shape))
        assert X.shape == shape


def test_muon_step_changes_weights_and_stays_finite():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(16, 8))
    opt = Muon([p], lr=0.02)
    p.grad = torch.randn_like(p)
    before = p.detach().clone()
    opt.step()
    assert not torch.equal(before, p.detach())
    assert torch.isfinite(p).all()


def test_muon_gets_only_block_matrices():
    cfg = ModelConfig(vocab_size=50, n_layer=1, n_embd=32, n_head=2, n_kv_head=1,
                      head_dim=16, d_ff=64, block_size=16)
    m = SLM(cfg)
    mo = build_optimizer(m, TrainConfig(optimizer="muon"))
    muon, adam = mo.optimizers
    assert all(p.ndim == 2 for g in muon.param_groups for p in g["params"])
    n_muon = sum(p.numel() for g in muon.param_groups for p in g["params"])
    n_adam = sum(p.numel() for g in adam.param_groups for p in g["params"])
    assert n_muon + n_adam == m.num_params()
    # the embedding (tied with lm_head) must be on AdamW
    emb = m.embed_tokens.weight
    assert any(p is emb for g in adam.param_groups for p in g["params"])


def test_default_schedule_start_leaves_a_fresh_run_unchanged():
    from slm.config import TrainConfig
    assert TrainConfig().schedule_start == 0
