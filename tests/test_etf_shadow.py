import json
import numpy as np
import pandas as pd
import pytest
from reversion_bot.etf_candidate import UNIVERSE
from reversion_bot.etf_allocation import initialize,advance
from research.etf_shadow import completed,update,save
from research.etf_allocation import simulate


def rows():
    return {s:pd.Series(dict(open=110.,close=110.,high=111.,low=109.,volume=1e6,
        ema200=100.,ema50=105.,ema20=108.,sma5=112.,rsi2=10.,atr=1.,adx=20.,prior_high20=115.,vol60=.20)) for s in UNIVERSE}


def test_monthly_transition_uses_prior_targets_not_current_prices_for_signal():
    prior=rows();state=initialize("2026-09-30",prior)
    current=rows()
    # End-of-day decline blocks tomorrow, but cannot retroactively erase a
    # first-of-month entry decided on September's completed bars.
    for r in current.values():r["close"]=90.
    state,event=advance(state,"2026-10-01",current)
    assert any(o["side"]=="buy" for o in event["simulated_orders"])
    assert not state["next_risk_on"]
    assert state["liquidate"]


def test_shadow_initialization_does_not_backfill_or_trade_midmonth():
    state=initialize("2026-09-28",rows())
    state,event=advance(state,"2026-09-29",rows())
    assert not event["simulated_orders"]
    assert state["cash"]==100000


def test_duplicate_transition_is_rejected_without_mutating_state():
    state=initialize("2026-09-28",rows())
    original=json.dumps(state,sort_keys=True)
    with pytest.raises(ValueError,match="strictly"):
        advance(state,"2026-09-28",rows())
    assert json.dumps(state,sort_keys=True)==original


def test_incomplete_day_cannot_create_completed_close_decisions():
    raw=pd.DataFrame({"date":["2026-09-25T04:00:00Z","2026-09-28T04:00:00Z"]})
    assert len(completed(raw,pd.Timestamp("2026-09-28T19:59:00Z")))==1
    assert len(completed(raw,pd.Timestamp("2026-09-28T20:21:00Z")))==2


def test_historical_and_shadow_transition_match():
    days=pd.date_range("2026-09-30",periods=4,tz="UTC")
    tape={d:rows() for d in days}
    state=initialize(days[0],tape[days[0]],cost_bps=16)
    curve=[state["equity"]]
    for i,day in enumerate(days[1:]):
        state,event=advance(state,day,tape[day],finalize=i==2)
        curve.append(event["equity"])
    result=simulate(tape,"2026-10-01","2026-10-04",16)
    assert result["equity_curve"]==pytest.approx(curve)


def raw():
    dates=pd.bdate_range("2025-10-01",periods=255,tz="UTC")
    rng=np.random.default_rng(44)
    c=100+np.cumsum(rng.normal(.05,.2,len(dates)))
    return pd.concat([pd.DataFrame(dict(symbol=s,date=dates,open=c,high=c+.2,
                          low=c-.2,close=c,volume=1e6)) for s in UNIVERSE],ignore_index=True)


def test_frozen_update_idempotence_and_strategy_version_guard():
    data=raw();now=data.date.max()+pd.Timedelta(days=1)
    ledger=update(data,now=now,code_version="frozen")
    assert ledger["events"]==[]
    assert update(data,ledger,now=now,code_version="frozen")==ledger
    with pytest.raises(ValueError,match="version changed"):
        update(data,ledger,now=now,code_version="changed")


def test_revised_prior_marks_cannot_rewrite_forward_history():
    data=raw();now=data.date.max()+pd.Timedelta(days=1)
    ledger=update(data,now=now,code_version="frozen")
    data.loc[data.date==data.date.max(),"close"]+=.1
    with pytest.raises(ValueError,match="marks revised"):
        update(data,ledger,now=now,code_version="frozen")


def test_atomic_json_save_and_load(tmp_path):
    path=tmp_path/"ledger.json"
    save(path,{"cash":100000.})
    assert json.loads(path.read_text())=={"cash":100000.}
    assert not path.with_name("ledger.json.tmp").exists()
