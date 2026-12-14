"""Persistent forward shadow ledger. DATA API ONLY; never submits orders.

Initialize once on the latest completed session, then process only NEW sessions.
The monthly policy begins in cash and first allocates on a month boundary.
Unchanged reruns are idempotent. Strategy code changes or revised prior marks
block updates rather than silently rewrite the forward record.
"""
from __future__ import annotations
import argparse,hashlib,json,os
from datetime import datetime,timedelta,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
from reversion_bot.etf_allocation import initialize,advance
from reversion_bot.single_instance import acquire_lock,release_lock
from .etf_candidate import prepare

ROOT=Path(__file__).resolve().parent.parent


def version():
    names=("reversion_bot/etf_candidate.py","reversion_bot/etf_allocation.py",
           "reversion_bot/indicators.py","research/etf_candidate.py",
           "research/etf_shadow.py","requirements-audit.lock")
    digest=hashlib.sha256()
    for name in names:
        digest.update(name.encode());digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def completed(raw,now):
    now=pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("now must be timezone aware")
    local=now.tz_convert("America/New_York")
    today=pd.Timestamp(local.date(),tz="UTC")
    dates=pd.to_datetime(raw.date,utc=True).dt.normalize()
    # Conservatively wait until 16:20 ET even on shortened sessions.
    include_today=(local.hour,local.minute)>=(16,20)
    return raw.loc[(dates<today)|((dates==today)&include_today)].copy()


def update(raw,ledger=None,*,now=None,code_version=None):
    now=now or datetime.now(timezone.utc)
    code_version=code_version or version()
    tape=prepare(completed(raw,now))
    latest=max(tape)
    if ledger is None:
        state=initialize(latest,tape[latest],cost_bps=16)
        return dict(schema=1,mode="shadow_no_orders",code_version=code_version,
                    initialized_utc=pd.Timestamp(now).isoformat(),
                    seed_session=state["last_session"],state=state,events=[])
    if ledger.get("schema")!=1 or ledger.get("mode")!="shadow_no_orders":
        raise ValueError("Invalid shadow ledger schema/mode")
    if ledger["code_version"]!=code_version:
        raise ValueError("Frozen strategy version changed; preserve ledger and start a separately named experiment")
    # Work on a copy: a failed price/coverage check cannot partially mutate state.
    out=json.loads(json.dumps(ledger))
    state=out["state"];last=pd.Timestamp(state["last_session"],tz="UTC")
    if last not in tape:
        raise ValueError("Last committed session absent from data")
    for symbol,old in state["last_closes"].items():
        if abs(float(tape[last][symbol].close)-old)>max(1e-7,abs(old)*1e-8):
            raise ValueError("Prior marks revised or corporate action detected; update refused pending review")
    for day in sorted(d for d in tape if d>last):
        state,event=advance(state,day,tape[day])
        out["events"].append(event)
    out["state"]=state
    return out


def save(path,ledger):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(ledger,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def refresh():
    from dotenv import load_dotenv
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed,Adjustment
    from reversion_bot.etf_candidate import UNIVERSE
    from run_real_backtest import _apply_http_timeout
    load_dotenv(ROOT/".env")
    client=StockHistoricalDataClient(os.environ["APCA_API_KEY_ID"],os.environ["APCA_API_SECRET_KEY"])
    _apply_http_timeout(client,30)
    request=StockBarsRequest(symbol_or_symbols=list(UNIVERSE),timeframe=TimeFrame.Day,
        start="2020-01-01",end=datetime.now(timezone.utc)-timedelta(minutes=20),
        feed=DataFeed.SIP,adjustment=Adjustment.SPLIT)
    try:
        return client.get_stock_bars(request).df.reset_index().rename(columns={"timestamp":"date"})
    except Exception as exc:
        raise RuntimeError("Market-data refresh failed: "+type(exc).__name__) from None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--refresh",action="store_true")
    source.add_argument("--csv",default=None)
    p.add_argument("--state",default=str(ROOT/"state/etf_shadow/ledger.json"))
    args=p.parse_args()
    path=Path(args.state);lock=path.with_suffix(".lock")
    acquired,pid=acquire_lock(lock)
    if not acquired:
        raise RuntimeError(f"Shadow ledger is in use by process {pid}")
    try:
        raw=refresh() if args.refresh else pd.read_csv(args.csv or ROOT/"state/etf_candidate_20260928/daily_sip.csv")
        old=json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        ledger=update(raw,old)
        if ledger!=old:
            save(path,ledger)
        s=ledger["state"]
        status=dict(mode=ledger["mode"],last_session=s["last_session"],
                    forward_sessions=len(ledger["events"]),equity=s["equity"],
                    return_pct=(s["equity"]/s["initial_equity"]-1)*100,
                    worst_drawdown_pct=s["worst_drawdown_pct"],positions=s["positions"],
                    pause_sessions=s["pause"],next_month_targets=s["next_weights"],
                    ledger=str(path),broker_orders_submitted=0)
        print(json.dumps(status,indent=2))
    finally:
        release_lock(lock)


if __name__=="__main__":
    main()
