"""Pure state transition for monthly ETF shadow allocation. NO order API.

Shared by historical research and the persistent forward shadow ledger.
"""
from __future__ import annotations
from copy import deepcopy
import math
from .etf_candidate import UNIVERSE, allocation_targets, risk_on


def initialize(prior_date, prior_rows, initial_equity=100000., cost_bps=16):
    if not math.isfinite(initial_equity) or initial_equity<=0 or not math.isfinite(cost_bps) or cost_bps<0:
        raise ValueError("Invalid equity/cost configuration")
    return dict(last_session=str(prior_date)[:10], cash=float(initial_equity), positions={},
                equity=float(initial_equity), initial_equity=float(initial_equity),
                peak=float(initial_equity), all_time_peak=float(initial_equity),
                worst_drawdown_pct=0.,pause=0,liquidate=False,cost_bps=float(cost_bps),
                next_weights=allocation_targets(prior_rows),next_risk_on=risk_on(prior_rows),
                last_closes={s:float(r.close) for s,r in prior_rows.items()})


def advance(state, session, rows, *, force_rebalance=False, finalize=False):
    date=str(session)[:10]
    if date<=state["last_session"]:
        raise ValueError("Session must advance strictly; duplicate replay refused")
    if set(rows)!=set(UNIVERSE):
        raise ValueError("Incomplete universe; shadow update refused")
    if any(not all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ("open","close")) for r in rows.values()):
        raise ValueError("Invalid prices")
    s=deepcopy(state)
    cash=s["cash"];positions=s["positions"];fee=s["cost_bps"]/20000
    monthly=date[:7]!=s["last_session"][:7] or force_rebalance
    if s["pause"]>0:
        s["pause"]-=1
        if s["pause"]==0:
            s["peak"]=cash
    weights=None
    if s["liquidate"] or s["pause"]>0 or not s["next_risk_on"]:
        weights={};s["liquidate"]=False
    elif monthly:
        weights=s["next_weights"]
    orders=[]
    def record(symbol,side,qty,price,reason):
        orders.append(dict(date=date,symbol=symbol,side=side,qty=qty,price=price,
                           fee=qty*price*fee,reason=reason,simulated=True))
    if weights is not None:
        equity=cash+sum(q*rows[k].open for k,q in positions.items())
        targets={k:int(equity*w/(rows[k].open*(1+fee))) for k,w in weights.items()}
        for k in sorted(set(positions)|set(targets)):
            q=positions.get(k,0);desired=targets.get(k,0)
            if q>desired:
                sell=q-desired;price=float(rows[k].open)
                cash+=sell*price*(1-fee);positions[k]=desired
                record(k,"sell",sell,price,"rebalance_or_risk_exit")
        for k in sorted(targets):
            buy=min(max(0,targets[k]-positions.get(k,0)),int(max(0,cash)/(rows[k].open*(1+fee))))
            if buy:
                price=float(rows[k].open);cash-=buy*price*(1+fee)
                positions[k]=positions.get(k,0)+buy
                record(k,"buy",buy,price,"monthly_rebalance")
        positions={k:q for k,q in positions.items() if q>0}
    if finalize:
        for k,q in positions.items():
            price=float(rows[k].close);cash+=q*price*(1-fee)
            record(k,"sell",q,price,"research_window_end")
        positions={}
    value=sum(q*rows[k].close for k,q in positions.items())
    equity=float(cash+value)
    s["peak"]=max(s["peak"],equity)
    s["all_time_peak"]=max(s["all_time_peak"],equity)
    s["worst_drawdown_pct"]=min(s["worst_drawdown_pct"],(equity/s["all_time_peak"]-1)*100)
    if s["pause"]==0 and equity<s["peak"]*.95:
        s["liquidate"]=True;s["pause"]=20
    s.update(cash=float(cash),positions=positions,equity=equity,last_session=date,
             next_weights=allocation_targets(rows),next_risk_on=risk_on(rows),
             last_closes={k:float(r.close) for k,r in rows.items()})
    event=dict(session=date,equity=equity,cash=float(cash),exposure_pct=float(value/equity*100) if equity>0 else 0.,
               simulated_orders=orders,pause_sessions=s["pause"],next_targets=s["next_weights"],
               risk_on=s["next_risk_on"])
    return s,event
