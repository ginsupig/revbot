import numpy as np
import pandas as pd
import pytest
from dataclasses import replace
from reversion_bot.config import RiskConfig
from reversion_bot.risk import RiskManager
from reversion_bot.models import ReversionDecision
from reversion_bot.indicators import calculate_rsi
from reversion_bot.ml import MLSignalLearner
from reversion_bot.analytics import max_drawdown
from research.engines.fills import long_exit
from research.engines.reference import _trade_returns
from research.daily_ranker import setup_outcomes
from research.pipeline import evaluate_sweep


def decision(**kw):
    return ReversionDecision(signal="LONG_REVERSION", reason="test",
                             **dict(dict(close=100., sma=105., atr=1.), **kw))


def test_high_conviction_cannot_raise_risk_cap():
    rm = RiskManager(RiskConfig(max_position_value_pct=1.0))
    p = rm.build_long_plan(100000, decision(), conviction_score=1.0)
    assert p.qty * p.risk_per_share <= 500
    assert p.max_account_risk == 500


@pytest.mark.parametrize("field", ["close", "atr", "sma"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_signal_cannot_be_sized(field, value):
    with pytest.raises(ValueError):
        RiskManager().build_long_plan(100000, decision(**{field: value}))


def test_round_lot_and_rounded_entry_still_respect_caps():
    cfg = RiskConfig(round_lot=25)
    p = RiskManager(cfg).build_long_plan(100000, decision(close=100.004))
    assert p.qty % 25 == 0
    assert p.qty * (p.entry_price - p.stop_price) <= 500 + 1e-8
    assert p.position_value <= 20000


@pytest.mark.parametrize("slope,expected", [(1, 100), (-1, 0), (0, 50)])
def test_rsi_monotonic_and_flat_tapes(slope, expected):
    close = pd.Series(100. + slope * np.arange(40))
    assert calculate_rsi(pd.DataFrame({"close": close})).iloc[-1] == expected
    assert MLSignalLearner.compute_rsi(close).iloc[-1] == expected


def test_calibration_purges_forward_label_boundary():
    learner = MLSignalLearner()
    for train, test in learner.model.cv.split(np.zeros((100, 1))):
        assert train[-1] + 1 < test[0]


def test_drawdown_includes_initial_loss_and_compounds():
    assert max_drawdown(pd.DataFrame({"pnl": [-.1, -.1]})) == pytest.approx(-.19)
    assert max_drawdown(pd.DataFrame({"pnl": []})) == 0


CFG = dict(stop=2., target=20., trail=2., hold=3)


def test_signal_bar_high_cannot_tighten_post_entry_stop():
    r = long_exit([150, 101, 102], [99, 99, 100], [100, 100, 101], [1, 1, 1], 0, CFG)
    assert r == (2, pytest.approx(.01))


def test_new_high_cannot_retroactively_stop_same_bar():
    # Bar 1 low 99 may precede high 110. Existing stop 98 survives.
    r = long_exit([100, 110, 111], [100, 99, 109], [100, 110, 110], [1, 1, 1], 0, CFG)
    assert r == (2, pytest.approx(.10))


def test_stop_gap_fills_at_open_not_stale_stop():
    r = long_exit([100, 92], [100, 89], [100, 91], [1, 1], 0, CFG, [100, 90])
    assert r == (1, pytest.approx(-.1))


def test_next_open_entry_checks_entry_bar_stop():
    r = long_exit([100, 101], [100, 90], [100, 91], [1, 1], 0, CFG, [100, 100], 1)
    assert r == (1, pytest.approx(-.02))


def test_terminal_position_is_booked_and_both_engines_agree():
    args = ([100, 101, 102], [100, 99, 100], [100, 100, 101], [1, 1, 1], [0], CFG)
    rets = _trade_returns(*args)
    setups = setup_outcomes(*args)
    assert rets == pytest.approx([.01 - .0008])
    assert setups[0][2] == rets[0]


def test_pipeline_rejects_tiny_positive_holdout():
    rng = np.random.default_rng(32)
    r = rng.normal(.01, .01, 300)
    result = evaluate_sweep({"x": r}, {"x": [.1]})
    assert result.verdict.startswith("REJECT")
    assert "insufficient" in result.verdict


def test_pipeline_rejects_edge_eaten_by_additional_cost():
    r = np.tile([.0003, .0005], 200)
    result = evaluate_sweep({"x": r}, {"x": r})
    assert result.passed_gate
    assert not result.cost_passed
    assert result.verdict.startswith("REJECT")


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_pipeline_rejects_nonfinite_returns(value):
    with pytest.raises(ValueError):
        evaluate_sweep({"x": [value]}, {"x": [.1]})
