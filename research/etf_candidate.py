"""Offline ETF portfolio research and shadow scan. Never submits orders.

Protocol: research/CANDIDATE_PROTOCOL_20260928.md. All fills are next-session
opens or gap-aware stops; close-based trails only become active next session.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from reversion_bot.etf_candidate import UNIVERSE,MODELS,enrich,candidates,risk_on


def prepare(raw):
    found=set(raw.symbol.unique())
    if found!=set(UNIVERSE):
        raise ValueError(f"Universe mismatch: {sorted(found)}")
    frames={s:enrich(raw.loc[raw.symbol==s].reset_index(drop=True)) for s in UNIVERSE}
    dates=frames["SPY"].index
    if any(not f.index.equals(dates) for f in frames.values()):
        raise ValueError("Incomplete or mismatched trading calendars")
    return {d:{s:frames[s].iloc[i] for s in UNIVERSE} for i,d in enumerate(dates)}


def simulate(tape,model,start,end,cost_bps=8,initial_equity=100000.):
    if initial_equity<=0 or not np.isfinite(initial_equity) or not np.isfinite(cost_bps) or cost_bps<0:
        raise ValueError("Invalid equity or costs")
    start,end=pd.Timestamp(start,tz="UTC"),pd.Timestamp(end,tz="UTC")
    days=[d for d in sorted(tape) if start<=d<end]
    cash=float(initial_equity)
    positions={}
    pending=[]
    curve=[cash]
    records=[]
    exposure=[]
    half=cost_bps/20000
    # A decision from the prior completed session can execute at the first open.
    prior=[d for d in sorted(tape) if d<start]
    if prior:
        pending=candidates(tape[prior[-1]],model)

    def close(symbol,price,date,reason):
        nonlocal cash
        p=positions.pop(symbol)
        fee=p["entry"]*p["qty"]*half
        cash+=p["qty"]*price-fee
        pnl=p["qty"]*(price-p["entry"])-2*fee
        records.append(dict(symbol=symbol,style=p["style"],entry_date=p["date"].isoformat(),
                            exit_date=date.isoformat(),entry=p["entry"],exit=price,
                            qty=p["qty"],net_pnl=pnl,reason=reason))

    for day in days:
        rows=tape[day]
        # Execute previous-close exit decisions or adverse overnight stop gaps.
        for symbol in list(positions):
            p=positions[symbol]; r=rows[symbol]
            if r.open<=p["stop"]:
                close(symbol,float(r.open),day,"gap_stop")
            elif p["exit_pending"]:
                close(symbol,float(r.open),day,"signal_or_time")
        for c in pending:
            if c.symbol in positions or len(positions)>=3:
                continue
            entry=float(rows[c.symbol].open)
            if c.stop<=0 or not c.stop<entry<=c.signal_close+.5*c.atr:
                continue
            equity=cash+sum(p["qty"]*float(rows[s].open) for s,p in positions.items())
            value=sum(p["qty"]*float(rows[s].open) for s,p in positions.items())
            heat=sum(p["qty"]*p["initial_risk"] for p in positions.values())
            risk=entry-c.stop
            # Budgets account for the entry fee's effect on equity.
            budgets=[.0025*equity/(risk+.0025*entry*half),
                     .20*equity/(entry*(1+.20*half)),
                     (.60*equity-value)/(entry*(1+.60*half)),
                     (.0075*equity-heat)/(risk+.0075*entry*half),
                     cash/(entry*(1+half))]
            qty=int(max(0,np.floor(min(budgets))))
            if qty<1:
                continue
            cash-=qty*entry*(1+half)
            positions[c.symbol]=dict(entry=entry,qty=qty,stop=c.stop,initial_risk=risk,
                atr=c.atr,style=c.style,peak=entry,held=0,max_hold=c.max_hold,
                exit_pending=False,date=day)
        for symbol in list(positions):
            p=positions[symbol]; r=rows[symbol]
            if r.low<=p["stop"]:
                close(symbol,float(p["stop"]),day,"stop")
                continue
            p["held"]+=1
            p["peak"]=max(p["peak"],float(r.close))
            if p["style"]=="breakout":
                p["stop"]=max(p["stop"],p["peak"]-3*p["atr"])
            p["exit_pending"]=bool(p["held"]>=p["max_hold"] or
                (p["style"]=="pullback" and r.close>=r.sma5) or
                (p["style"]=="breakout" and r.close<r.ema20))
        if day==days[-1]:
            for s in list(positions):
                close(s,float(rows[s].close),day,"window_end")
        value=sum(p["qty"]*float(rows[s].close) for s,p in positions.items())
        equity=cash+value
        curve.append(equity)
        exposure.append(value/equity if equity>0 else 0.)
        pending=[c for c in candidates(rows,model) if c.symbol not in positions]
    pnl=np.array([t["net_pnl"] for t in records])
    eq=np.asarray(curve)
    wins,losses=pnl[pnl>0].sum(),-pnl[pnl<0].sum()
    dd=float((eq/np.maximum.accumulate(eq)-1).min()*100)
    return dict(trades=len(records),return_pct=float((eq[-1]/initial_equity-1)*100),
                max_drawdown_pct=dd,profit_factor=float(wins/losses) if losses>0 else None,
                avg_exposure_pct=float(np.mean(exposure)*100) if exposure else 0.,
                final_equity=float(eq[-1]),equity_curve=curve,trade_records=records)


def compact(result):
    return {k:v for k,v in result.items() if k not in ("equity_curve","trade_records")}


def choose(metrics):
    eligible=[m for m,r in metrics.items() if r["trades"]>=30 and r["return_pct"]>0]
    return max(eligible,key=lambda m:metrics[m]["return_pct"]/max(abs(metrics[m]["max_drawdown_pct"]),.01)) if eligible else None


def benchmark(tape,start,end,cost=8):
    days=[d for d in sorted(tape) if pd.Timestamp(start,tz="UTC")<=d<pd.Timestamp(end,tz="UTC")]
    if not days:
        return {}
    spy=tape[days[-1]]["SPY"].close/tape[days[0]]["SPY"].open-1-cost/10000
    basket=np.mean([tape[days[-1]][s].close/tape[days[0]][s].open-1-cost/10000 for s in UNIVERSE])
    return dict(spy_price_return_pct=float(spy*100),sixty_pct_equal_weight_price_return_pct=float(basket*60))


def run(csv,output):
    raw=pd.read_csv(csv)
    tape=prepare(raw)
    result=dict(data_sha256=hashlib.sha256(Path(csv).read_bytes()).hexdigest(),
                universe=list(UNIVERSE),protocol="research/CANDIDATE_PROTOCOL_20260928.md",
                fixed={},walkforward=[],promoted=False)
    # Select exclusively on 2020-2024 at 16 bps before validation/holdout.
    training={m:compact(simulate(tape,m,"2020-01-01","2025-01-01",16)) for m in MODELS}
    selected=choose(training)
    result["training_at_16bps"]=training
    result["selected"]=selected
    print("Training",json.dumps(training),"selected",selected,flush=True)
    for m in MODELS:
        result["fixed"][m]={"validation_2025":{str(c):compact(simulate(tape,m,"2025-01-01","2026-01-01",c)) for c in (8,16,24)}}
    # Holdout only for the single training-selected model, never the runners-up.
    result["holdout_2026"]={str(c):compact(simulate(tape,selected,"2026-01-01","2026-09-26",c)) for c in (8,16,24)} if selected else {}
    curves={c:[100000.] for c in (8,16,24)}
    trades={c:[] for c in curves}
    for test in pd.date_range("2022-01-01","2025-07-01",freq="2QS"):
        start=(test-pd.DateOffset(months=24)).strftime("%Y-%m-%d")
        cut=test.strftime("%Y-%m-%d"); end=(test+pd.DateOffset(months=6)).strftime("%Y-%m-%d")
        train={m:compact(simulate(tape,m,start,cut,16)) for m in MODELS}
        winner=choose(train)
        fold=dict(train_start=start,test_start=cut,test_end=end,selected=winner,training=train,results={})
        for c in curves:
            if winner:
                r=simulate(tape,winner,cut,end,c,curves[c][-1])
                curves[c].extend(r["equity_curve"][1:]);trades[c].extend(r["trade_records"])
                fold["results"][str(c)]=compact(r)
            else:
                fold["results"][str(c)]=dict(trades=0,return_pct=0.,max_drawdown_pct=0.)
        result["walkforward"].append(fold)
        print("Fold",cut,winner,flush=True)
    result["walkforward_summary"]={}
    for c,curve in curves.items():
        eq=np.array(curve);pnl=np.array([t["net_pnl"] for t in trades[c]])
        loss=-pnl[pnl<0].sum()
        result["walkforward_summary"][str(c)]=dict(trades=len(pnl),return_pct=float((eq[-1]/eq[0]-1)*100),
            max_drawdown_pct=float((eq/np.maximum.accumulate(eq)-1).min()*100),
            profit_factor=float(pnl[pnl>0].sum()/loss) if loss else None)
    last=max(tape);rows=tape[last]
    result["snapshot"]=dict(asof=last.isoformat(),risk_on=risk_on(rows),
        spy_close=float(rows["SPY"].close),spy_ema200=float(rows["SPY"].ema200),
        spy_atr_pct=float(rows["SPY"].atr/rows["SPY"].close*100),
        breadth_above_ema200_pct=sum(r.close>r.ema200 for r in rows.values())/len(rows)*100,
        candidates=[c.__dict__ for c in candidates(rows,selected)] if selected else [])
    result["benchmarks"]={"validation_2025":benchmark(tape,"2025-01-01","2026-01-01"),
                            "holdout_2026":benchmark(tape,"2026-01-01","2026-09-26")}
    result["limitations"]=["Research only; no brokerage execution or orders.",
        "Daily split-adjusted SIP prices; cash distributions not credited to strategy or benchmarks.",
        "OHLC fills and assumed friction; no quote/queue simulation or halt model.",
        "Stops can lose beyond planned risk; daily marked drawdown misses intraday troughs.",
        "Correlated ETF exposures; no assertion of independent trade samples or statistical significance.",
        "Parameters frozen for this study, but broad market history is already known; forward proof still required.",
        "Walk-forward begins flat at each six-month boundary and excludes the final 2026 holdout."]
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:result[k] for k in ("selected","holdout_2026","walkforward_summary","snapshot")},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv");p.add_argument("--output",default="state/etf_candidate_20260928/results.json")
    a=p.parse_args();run(a.csv,a.output)
