"""Frozen ETF strategy candidate. Pure decisions; no broker calls.

Daily signals require completed bars. Intended for research and shadow scans
until independent evidence and execution tests justify deployment.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .indicators import calculate_atr, calculate_adx, calculate_rsi

UNIVERSE = tuple("SPY QQQ IWM DIA XLF XLE XLV XLI XLP XLU XLK XLY XLB".split())
MODELS = ("pullback", "breakout", "regime_switch")

@dataclass(frozen=True)
class Candidate:
    symbol: str
    style: str
    signal_close: float
    atr: float
    stop: float
    score: float
    max_hold: int


def enrich(raw):
    required={"date","open","high","low","close","volume"}
    if not required.issubset(raw.columns):
        raise ValueError("Missing OHLCV/date columns")
    frame=raw.copy()
    frame.index=pd.DatetimeIndex(pd.to_datetime(frame.date,utc=True)).normalize()
    if frame.index.hasnans or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Daily dates must be unique and increasing")
    vals=frame[["open","high","low","close","volume"]].to_numpy(float)
    if not np.isfinite(vals).all() or (vals[:,:4]<=0).any() or (vals[:,4]<0).any():
        raise ValueError("Invalid OHLCV")
    if ((frame.high<frame[["open","close","low"]].max(axis=1)) |
        (frame.low>frame[["open","close","high"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC geometry")
    c=frame.close.astype(float)
    for n in (20,50,200):
        frame[f"ema{n}"]=c.ewm(span=n,adjust=False,min_periods=n).mean()
    frame["vol60"]=c.pct_change().rolling(60,min_periods=60).std(ddof=1)*np.sqrt(252)
    frame["sma5"]=c.rolling(5).mean()
    frame["rsi2"]=calculate_rsi(frame,2)
    frame["atr"]=calculate_atr(frame,14)
    frame["adx"]=calculate_adx(frame,14)
    frame["prior_high20"]=frame.high.rolling(20).max().shift(1)
    return frame


def risk_on(rows):
    spy=rows.get("SPY")
    if spy is None or len(rows)!=len(UNIVERSE):
        return False
    if not np.isfinite([spy.ema200,spy.atr]).all() or spy.atr<=0:
        return False
    breadth=sum(bool(r.close>r.ema200) for r in rows.values())/len(UNIVERSE)
    return bool(spy.close>spy.ema200 and spy.atr/spy.close<=.03 and breadth>=.4)


def candidates(rows,model):
    if model not in MODELS:
        raise ValueError("Unknown model")
    if not risk_on(rows):
        return []
    result=[]
    for symbol in sorted(rows):
        r=rows[symbol]
        if not np.isfinite([r.ema200,r.ema50,r.atr,r.sma5,r.rsi2,r.adx,r.prior_high20]).all():
            continue
        if not (r.close>r.ema200 and r.ema50>r.ema200 and r.atr>0):
            continue
        style=model if model!="regime_switch" else ("breakout" if r.adx>=25 else "pullback")
        if style=="pullback" and r.rsi2<15 and r.close<r.sma5:
            result.append(Candidate(symbol,style,float(r.close),float(r.atr),float(r.close-2*r.atr),
                                    float((15-r.rsi2)/15+(r.sma5-r.close)/r.atr),10))
        elif style=="breakout" and r.close>r.prior_high20:
            result.append(Candidate(symbol,style,float(r.close),float(r.atr),float(r.close-2.5*r.atr),
                                    float((r.close-r.prior_high20)/r.atr),40))
    return sorted(result,key=lambda c:(-c.score,c.symbol))


def allocation_targets(rows):
    """Fixed monthly long/cash target weights, based only on completed bars."""
    if not risk_on(rows):
        return {}
    vol=float(rows["SPY"].get("vol60",np.nan))
    if not np.isfinite(vol) or vol<=0:
        return {}
    budget=min(.60,.10/vol)
    return {s:budget/len(UNIVERSE) for s in UNIVERSE
            if s in rows and rows[s].close>rows[s].ema200}
