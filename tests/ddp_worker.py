"""Run under torchrun by test_ddp.py. Rank 1 crashes once, right after a checkpoint."""
import functools
import json
import os
import sys

import torch.distributed as dist

from slm.config import ModelConfig, TrainConfig
from slm.train import Trainer, train_entry

if sys.platform == "win32":   # Windows PyTorch builds lack libuv
    # torch.distributed.rendezvous is a function that hides the module of the same name
    sys.modules["torch.distributed.rendezvous"].TCPStore = functools.partial(dist.TCPStore, use_libuv=False)

data, out, crash = sys.argv[1], sys.argv[2], sys.argv[3] == "crash"
rank = int(os.environ["RANK"])
attempt = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
real_step = Trainer.train_step


def step(self, store):
    if crash and attempt == 0 and rank == 1 and self.state.step == 4:
        raise RuntimeError("simulated CUDA out of memory")
    return real_step(self, store)


Trainer.train_step = step
mc = ModelConfig(vocab_size=512, n_layer=2, n_embd=64, n_head=4, n_kv_head=2,
                 head_dim=16, d_ff=128, block_size=64)
tc = TrainConfig(seq_len=32, micro_batch=2, grad_accum=2, warmup_steps=2, total_steps=8,
                 eval_every=10_000, eval_batches=1, out_dir=out, seed=7,
                 ckpt_every_min=0.0)   # checkpoint after every step
res = train_entry(mc, tc, data, data, time_budget_hours=1.0)
if rank == 0:
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump({**res, "attempt": attempt}, f)
