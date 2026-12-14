import numpy as np
import pandas as pd
import pytest
from reversion_bot.models import ReversionDecision
from research.audit_reversion import prepare, simulate
from research.run import run_gated_sweep


def bars():
    return pd.DataFrame(dict(
        date=pd.date_range("2025-01-02 14:55", periods=3, freq="5min", tz="UTC"),
        open=[100.,100.,100.], high=[101.,101.,101.], low=[99.,99.,99.],
        close=[100.,100.,100.], volume=[1e6]*3, sma=[105.]*3))


def test_diagnostic_terminal_and_cost_accounting():
    df=bars()
    d=ReversionDecision(signal="LONG_REVERSION", reason="test", close=100., sma=105., atr=1.)
    res=simulate(df,{0:d},"2025-01-01","2026-01-01",8)
    assert res["trades"] == 1
    assert res["return_pct"] == pytest.approx(-.012)
    assert res["mean_trade_bps"] == pytest.approx(-8)


def test_diagnostic_limit_gap_is_not_filled():
    df=bars(); df.loc[1,"open"]=100.20
    d=ReversionDecision(signal="LONG_REVERSION", reason="test", close=100., sma=105., atr=1.)
    res=simulate(df,{0:d},"2025-01-01","2026-01-01")
    assert res["trades"] == 0 and res["skipped_limit"] == 1


def test_diagnostic_gap_stop_realizes_loss_beyond_stop():
    df=bars(); df.loc[2,["open","high","low","close"]]=[90.,91.,89.,90.]
    d=ReversionDecision(signal="LONG_REVERSION", reason="test", close=100., sma=105., atr=1.)
    res=simulate(df,{0:d},"2025-01-01","2026-01-01",8)
    assert res["return_pct"] == pytest.approx(-1.512)


def test_research_sweep_uses_common_time_boundary(monkeypatch):
    import research.run as runner
    calls=[]
    def fake_sweep(frame,*a,start_index=0,**kw):
        calls.append((frame.date.min(),frame.date.max(),start_index))
        return {"x": np.array([[len(frame)-1,.01]])}
    monkeypatch.setattr(runner,"sweep",fake_sweep)
    def fetch(sym,*a):
        start="2024-01-01" if sym=="A" else "2024-02-01"
        return pd.DataFrame({"date":pd.date_range(start,"2024-06-01",tz="UTC")})
    run_gated_sweep(fetch,["A","B"],"2024-01-01","2024-06-01","1Day",[.05],[40],min_bars=10)
    assert calls[0][1] == calls[2][1]
    assert calls[1][2] != calls[3][2]  # same cutoff date, different row positions
