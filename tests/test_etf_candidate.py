import numpy as np
import pandas as pd
import pytest
from reversion_bot.etf_candidate import UNIVERSE,enrich,candidates,risk_on
from research.etf_candidate import simulate,choose


def rows():
    return {s:pd.Series(dict(open=110.,high=111.,low=109.,close=110.,volume=1e6,
        ema200=100.,ema50=105.,ema20=108.,sma5=112.,rsi2=10.,atr=1.,adx=20.,prior_high20=115.)) for s in UNIVERSE}


def tape():
    return {pd.Timestamp(d,tz="UTC"):rows() for d in ("2025-01-01","2025-01-02","2025-01-03")}


def test_regime_missing_or_bad_benchmark_blocks_entries():
    r=rows();assert risk_on(r)
    del r["SPY"]
    assert not risk_on(r) and candidates(r,"pullback")==[]
    r=rows();r["SPY"]["close"]=90.
    assert not risk_on(r)


def test_breadth_and_volatility_gate():
    r=rows()
    for s in list(UNIVERSE)[1:]:r[s]["ema200"]=120.
    assert not risk_on(r)
    r=rows();r["SPY"]["atr"]=5.
    assert not risk_on(r)


def test_switch_routes_only_by_causal_adx():
    r=rows();assert candidates(r,"regime_switch")
    for x in r.values():x["adx"]=30.
    assert candidates(r,"regime_switch")==[]
    for x in r.values():x["prior_high20"]=109.
    assert all(c.style=="breakout" for c in candidates(r,"regime_switch"))


def test_entry_risk_caps_and_cost_cash_reconcile():
    r=simulate(tape(),"pullback","2025-01-02","2025-01-04",16)
    trades=r["trade_records"]
    assert len(trades)==3
    assert sum(t["qty"]*2 for t in trades)<=750
    assert sum(t["qty"]*t["entry"] for t in trades)<=60000
    assert all(t["qty"]*t["entry"]<=20000 for t in trades)
    assert r["final_equity"]-100000==pytest.approx(sum(t["net_pnl"] for t in trades))
    assert all(t["entry_date"].startswith("2025-01-02") for t in trades)


def test_adverse_gap_stop_does_not_fill_at_stale_stop():
    t=tape()
    for r in t[pd.Timestamp("2025-01-03",tz="UTC")].values():
        r["open"]=100.;r["high"]=101.;r["low"]=99.;r["close"]=100.
    result=simulate(t,"pullback","2025-01-02","2025-01-04")
    assert result["trade_records"]
    assert all(x["exit"]==100 and x["reason"]=="gap_stop" for x in result["trade_records"])


def test_entry_bar_stop_is_checked():
    t=tape()
    for r in t[pd.Timestamp("2025-01-02",tz="UTC")].values():r["low"]=107.
    result=simulate(t,"pullback","2025-01-02","2025-01-03")
    assert all(x["exit"]==108 and x["reason"]=="stop" for x in result["trade_records"])


def test_chasing_gap_is_skipped():
    t=tape()
    for r in t[pd.Timestamp("2025-01-02",tz="UTC")].values():r["open"]=112.
    result=simulate(t,"pullback","2025-01-02","2025-01-03")
    assert result["trades"]==0


def test_features_and_prior_breakout_level_are_causal():
    c=100+np.cumsum(np.random.default_rng(1).normal(.05,.3,300))
    raw=pd.DataFrame(dict(date=pd.date_range("2024-01-01",periods=300,tz="UTC"),
                         open=c,high=c+.2,low=c-.2,close=c,volume=1e6))
    full=enrich(raw);prefix=enrich(raw.iloc[:260])
    pd.testing.assert_frame_equal(full.iloc[:260],prefix)
    assert full.prior_high20.iloc[-1]==pytest.approx(raw.high.iloc[-21:-1].max())


def test_training_selection_rejects_thin_or_losing_results():
    assert choose({"x":dict(trades=2,return_pct=10,max_drawdown_pct=-1)}) is None
    assert choose({"x":dict(trades=50,return_pct=-1,max_drawdown_pct=-2)}) is None



def test_allocation_weights_respect_volatility_and_cash_budget():
    from reversion_bot.etf_candidate import allocation_targets
    r=rows()
    for row in r.values():row["vol60"]=.20
    weights=allocation_targets(r)
    assert sum(weights.values())==pytest.approx(.5)
    assert len(weights)==13
    r["QQQ"]["ema200"]=120.
    assert sum(allocation_targets(r).values())==pytest.approx(.5*12/13)


def allocation_tape():
    t=tape()
    for rs in t.values():
        for row in rs.values():row["vol60"]=.20
    return t


def test_monthly_allocation_cash_and_fees_reconcile():
    from research.etf_allocation import simulate as allocation
    r=allocation(allocation_tape(),"2025-01-02","2025-01-04",16)
    orders=r["order_records"]
    buys=sum(x["qty"]*x["price"] for x in orders if x["side"]=="buy")
    sells=sum(x["qty"]*x["price"] for x in orders if x["side"]=="sell")
    assert buys<=50000
    assert buys==sells
    assert r["equity_curve"][-1]==pytest.approx(100000-(buys+sells)*.0008)
    assert len([x for x in orders if x["side"]=="buy"])==13


def test_allocation_drawdown_exit_occurs_next_open_not_previous_close():
    from research.etf_allocation import simulate as allocation
    t=allocation_tape()
    for row in t[pd.Timestamp("2025-01-02",tz="UTC")].values():
        row["close"]=80.;row["low"]=79.
    for row in t[pd.Timestamp("2025-01-03",tz="UTC")].values():
        row["open"]=75.;row["low"]=74.;row["close"]=76.
    r=allocation(t,"2025-01-02","2025-01-04",8)
    sales=[x for x in r["order_records"] if x["side"]=="sell"]
    assert sales and all(x["price"]==75 for x in sales)
    assert all(x["date"].startswith("2025-01-03") for x in sales)


def test_missing_realized_volatility_blocks_allocation():
    from reversion_bot.etf_candidate import allocation_targets
    assert allocation_targets(rows())=={}
