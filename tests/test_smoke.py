"""`--smoke` end to end: tokenizer -> prepare -> train -> checkpoint -> resume -> export -> generate.

Offline (SLM_OFFLINE=1) so it is deterministic; uses real stdlib source text."""
import json
import os
import sysconfig

import pytest

from slm.cli import main


def test_smoke_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_OFFLINE", "1")
    monkeypatch.setenv("SLM_FORCE_CPU", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    text_dir = os.path.join(sysconfig.get_paths()["stdlib"], "json")
    out = str(tmp_path / "smoke")
    rc = main(["smoke", "--out", out, "--local-text", text_dir,
               "--train-tokens", "60000", "--val-tokens", "5000", "--shard-tokens", "30000"])
    assert rc == 0
    report = json.load(open(os.path.join(out, "smoke_report.json"), encoding="utf-8"))
    assert report["ok"] is True
    st = report["stages"]
    assert st["prepare"]["shards_verified"] >= 2
    assert st["train_resume"]["resumed"] is True
    assert st["train_resume"]["step"] == 30
    assert st["export"]["loaded"] is True
