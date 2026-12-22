"""The benchmark summary reads lm-eval's results file and compares models fairly."""
import json

from slm.cli import compare_table, lm_eval_scores


def _write(dir_, results):
    d = dir_ / "model"
    d.mkdir(parents=True)
    (d / "results_2026-12-22T00-00-00.json").write_text(json.dumps({"results": results}))


def test_scores_and_table(tmp_path):
    _write(tmp_path / "ours", {
        "arc_easy": {"alias": "arc_easy", "acc,none": 0.50, "acc_stderr,none": 0.01,
                     "acc_norm,none": 0.48, "acc_norm_stderr,none": 0.01},
        "lambada_openai": {"acc,none": 0.30, "perplexity,none": 40.0}})
    _write(tmp_path / "gpt2", {
        "arc_easy": {"acc,none": 0.44, "acc_norm,none": 0.40},
        "lambada_openai": {"acc,none": 0.33, "perplexity,none": 35.0}})
    ours = lm_eval_scores(str(tmp_path / "ours"))
    assert ours["arc_easy"]["acc_norm"] == 0.48 and ours["arc_easy"]["acc_stderr"] == 0.01
    table = compare_table({"ours": ours, "gpt2": lm_eval_scores(str(tmp_path / "gpt2"))}, "ours")
    assert "| arc_easy (acc_norm) | 48.0 | 40.0 | +8.0 |" in table
    assert "| lambada_openai (acc) | 30.0 | 33.0 | -3.0 |" in table
    assert "| lambada_openai (perplexity, lower is better) | 40.0 | 35.0 | - |" in table
