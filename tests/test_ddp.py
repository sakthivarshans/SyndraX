"""Two real processes (gloo, CPU): one crashes, torchrun restarts, training still finishes."""
import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _launch(corpus, out, mode):
    env = {**os.environ, "SLM_FORCE_CPU": "1", "CUDA_VISIBLE_DEVICES": "", "USE_LIBUV": "0",
           "OMP_NUM_THREADS": "1", "PYTHONPATH": os.path.dirname(HERE)}
    cmd = [sys.executable, os.path.join(HERE, "ddp_launch.py"), "--standalone",
           "--nproc_per_node=2", "--max-restarts=1", "--monitor-interval=0.2",
           os.path.join(HERE, "ddp_worker.py"), corpus["data"], out, mode]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    ck = torch.load(os.path.join(out, "ckpt", "ckpt_00000008.pt"), weights_only=False)
    return json.load(open(os.path.join(out, "result.json"))), ck["model"]


def test_crash_on_one_rank_restarts_and_matches_clean_run(corpus_dir, tmp_path):
    clean, a = _launch(corpus_dir, str(tmp_path / "clean"), "clean")
    crashed, b = _launch(corpus_dir, str(tmp_path / "crash"), "crash")
    assert clean["attempt"] == 0 and clean["step"] == 8
    assert crashed["attempt"] == 1 and crashed["resumed"] is True and crashed["step"] == 8
    assert all(torch.equal(a[k], b[k]) for k in a)
