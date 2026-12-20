import pytest

from slm.config import PRESETS, count_params
from slm.planner import Candidate, choose_plan


def _cands():
    return [Candidate("85m", 85_000_000, 100_000.0),
            Candidate("125m", 125_000_000, 70_000.0),
            Candidate("160m", 160_000_000, 50_000.0)]


def test_token_budget_is_throughput_times_time():
    # 1 GPU-hour at 100k tok/s = 3.6e8 tokens
    plan = choose_plan([Candidate("x", 10_000_000, 100_000.0)], gpu_hours=1.0)
    assert plan.tokens == min(40 * 10_000_000, int(100_000 * 3600))
    assert plan.tokens_per_param == pytest.approx(plan.tokens / 10_000_000)


def test_chooses_largest_model_meeting_20_tokens_per_param():
    # budget = tps * 3600 * H. For 20 tok/param we need budget >= 20N.
    # With H=20: 85m budget = 100k*72000 = 7.2e9 (ratio 84.7 -> capped at 40)
    #            125m budget = 70k*72000 = 5.04e9 (ratio 40.3 -> 40 ok)
    #            160m budget = 50k*72000 = 3.6e9 (ratio 22.5 -> feasible)
    plan = choose_plan(_cands(), gpu_hours=20.0)
    assert plan.name == "160m"
    assert 20 <= plan.tokens_per_param <= 40


def test_drops_a_model_that_cannot_reach_20_tokens_per_param():
    # at H=10 the 160m budget is 1.8e9 = 11.25 tok/param -> infeasible
    plan = choose_plan(_cands(), gpu_hours=10.0)
    assert plan.name == "125m"
    assert plan.tokens_per_param >= 20


def test_manual_model_override_and_token_override():
    plan = choose_plan(_cands(), gpu_hours=20.0, model_override="85m", tokens_override=1_000_000_000)
    assert plan.name == "85m" and plan.tokens == 1_000_000_000


def test_gpu_hours_are_consistent_with_tokens():
    plan = choose_plan(_cands(), gpu_hours=20.0)
    assert plan.gpu_hours == pytest.approx(plan.tokens / (plan.tok_per_s * 3600))
    assert plan.train_flops == pytest.approx(6 * plan.n_params * plan.tokens)


def test_no_feasible_plan_raises():
    with pytest.raises(RuntimeError):
        choose_plan(_cands(), gpu_hours=0.01)


def test_unmeasured_candidates_are_skipped():
    c = [Candidate("85m", 85_000_000, None), Candidate("125m", 125_000_000, 70_000.0)]
    assert choose_plan(c, gpu_hours=20.0).name == "125m"


def test_presets_param_counts_are_what_the_planner_expects():
    names = {n: count_params(c) for n, c in PRESETS.items() if n != "tiny"}
    assert names["85m"] < names["125m"] < names["160m"]
