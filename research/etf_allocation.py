"""Exploratory monthly ETF allocation replay; no broker calls.

Specified after initial candidate results. Reused 2025/2026 data are NOT a new
holdout. This is a lower-turnover design diagnostic, not a profitability claim.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from reversion_bot.etf_candidate import allocation_targets,risk_on
from .etf_candidate import prepare,benchmark


def simulate(tape,start,end,cost_bps=8):
    if not np.isfinite(cost_bps) or cost_bps<0:
        raise ValueError("invalid costs")
    from reversion_bot.etf_allocation import initialize,advance
    all_days=sorted(tape)
    start,end=pd.Timestamp(start,tz="UTC"),pd.Timestamp(end,tz="UTC")
    days=[d for d in all_days if start<=d<end]
    prior=[d for d in all_days if d<start]
    prior_date=prior[-1] if prior else start-pd.Timedelta(days=1)
    state=initialize(prior_date,tape[prior[-1]] if prior else {},cost_bps=cost_bps)
    curve=[state["equity"]];orders=[];exposure=[]
    for i,day in enumerate(days):
        state,event=advance(state,day,tape[day],force_rebalance=i==0,finalize=i==len(days)-1)
        curve.append(event["equity"]);orders.extend(event["simulated_orders"])
        exposure.append(event["exposure_pct"]/100)
    eq=np.asarray(curve);returns=np.diff(eq)/eq[:-1]
    sd=returns.std(ddof=1) if len(returns)>1 else 0.
    return dict(return_pct=float((eq[-1]/100000-1)*100),
        max_drawdown_pct=float((eq/np.maximum.accumulate(eq)-1).min()*100),
        daily_sharpe=float(returns.mean()/sd*np.sqrt(252)) if sd>0 else 0.,
        avg_exposure_pct=float(np.mean(exposure)*100) if exposure else 0.,
        orders=len(orders),equity_curve=curve,order_records=orders)


def run(csv,output):
    tape=prepare(pd.read_csv(csv))
    windows={"development_2020_2024":("2020-01-01","2025-01-01"),
             "reused_2025":("2025-01-01","2026-01-01"),
             "reused_2026":("2026-01-01","2026-09-26"),
             "replay_2022_2025":("2022-01-01","2026-01-01")}
    result=dict(protocol="research/CANDIDATE_PROTOCOL_20260928.md#iteration-2",promoted=False,
                fresh_holdout=False,windows={},snapshot={})
    for label,(start,end) in windows.items():
        result["windows"][label]={}
        for c in (8,16,24):
            r=simulate(tape,start,end,c)
            result["windows"][label][str(c)]={k:v for k,v in r.items() if k not in ("equity_curve","order_records")}
        result["windows"][label]["benchmark"]=benchmark(tape,start,end)
        print(label,json.dumps(result["windows"][label]),flush=True)
    last=max(tape)
    result["snapshot"]=dict(asof=last.isoformat(),risk_on=risk_on(tape[last]),
                             next_month_target_weights=allocation_targets(tape[last]))
    result["limitations"]=["Exploratory reused data; independent forward evidence required.",
        "Market exposure, not demonstrated alpha; compare differing exposure levels carefully.",
        "Split-adjusted price returns omit distributions; cash earns zero.",
        "Daily volatility/close data; orders and costs simulated, gaps not bounded by the 5% drawdown trigger.",
        "Monthly target weights are not orders to trade today. Regime, pause, current holdings and calendar must be checked."]
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print("snapshot",json.dumps(result["snapshot"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("csv")
    p.add_argument("--output",default="state/etf_candidate_20260928/allocation_results.json")
    a=p.parse_args();run(a.csv,a.output)
