"""Rolling, offline walk-forward replay of the audited AAPL simulation.

Previously inspected data: this is chronological validation, not a new holdout.
Uses the five existing variants without expanding the search after seeing OOS.
Six calendar months train, three months test (last fold ends 2026-09-26).
Training ranks by account return at 16 bps. The qualified policy requires
30 completed training trades and positive training return; otherwise cash.
A forced-winner comparator reveals performance even when that gate abstains.
All test policies use the SAME training selection at each cost scenario.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .audit_reversion import VARIANTS, prepare, simulate


def folds():
    for test_start in pd.date_range("2025-07-01", "2026-07-01", freq="QS"):
        train_start = test_start - pd.DateOffset(months=6)
        test_end = min(test_start + pd.DateOffset(months=3), pd.Timestamp("2026-09-26"))
        yield tuple(t.strftime("%Y-%m-%d") for t in (train_start, test_start, test_end))


def select(training, qualified):
    pool = {n: m for n, m in training.items()
            if m["trades"] > 0 and (not qualified or
               (m["trades"] >= 30 and m["return_pct"] > 0))}
    return max(sorted(pool), key=lambda n: pool[n]["return_pct"]) if pool else None


def summarize(curve, pnl):
    equity = np.asarray(curve, float)
    p = np.asarray(pnl, float)
    wins, losses = p[p>0].sum(), -p[p<0].sum()
    return dict(trades=len(p), return_pct=(equity[-1]/equity[0]-1)*100,
                max_drawdown_pct=float((equity/np.maximum.accumulate(equity)-1).min()*100),
                profit_factor=float(wins/losses) if losses else None,
                net_pnl=float(p.sum()))


def run(csv, output):
    raw = pd.read_csv(csv)
    prepared = {}
    for name, params in VARIANTS.items():
        prepared[name] = prepare(raw, params)
        print("prepared", name, flush=True)
    report = dict(data_sha256=hashlib.sha256(Path(csv).read_bytes()).hexdigest(),
                  protocol=__doc__, simulator="research.audit_reversion",
                  promoted=False, folds=[], summary={})
    books = {(policy, cost): dict(curve=[100000.], pnl=[])
             for policy in ("baseline", "forced_selection", "qualified_selection")
             for cost in (8,16,24)}
    for train_start, test_start, test_end in folds():
        # Simulator restricts execution/realized labels to the training window.
        # Precomputed indicators are causal; no test returns enter select().
        training = {n: simulate(*prepared[n], train_start, test_start, 16)
                    for n in VARIANTS}
        choices = dict(baseline="baseline", forced_selection=select(training, False),
                       qualified_selection=select(training, True))
        fold = dict(train_start=train_start, train_end_exclusive=test_start,
                    test_start=test_start, test_end_exclusive=test_end,
                    training_at_16bps=training, choices=choices, results={})
        for policy, choice in choices.items():
            fold["results"][policy] = {}
            for cost in (8,16,24):
                book = books[policy,cost]
                if choice is None:
                    metrics = dict(trades=0, return_pct=0., max_drawdown_pct=0., pf=None)
                else:
                    metrics = simulate(*prepared[choice],test_start,test_end,cost,
                                       initial_equity=book["curve"][-1],details=True)
                    book["curve"].extend(metrics.pop("equity_curve")[1:])
                    book["pnl"].extend(metrics.pop("trade_pnl"))
                    metrics.pop("final_equity")
                fold["results"][policy][str(cost)] = metrics
        report["folds"].append(fold)
        print("fold",test_start,"choices",choices,flush=True)
    for (policy,cost),book in books.items():
        report["summary"].setdefault(policy,{})[str(cost)] = summarize(book["curve"],book["pnl"])
    report["limitations"] = [
        "Previously inspected data; no new untouched holdout.",
        "Single-symbol OHLC diagnostic, not full live-service execution parity.",
        "Historical quotes, SPY gate, adaptive routing and full governor omitted.",
        "Portfolio equity compounds through test folds; each begins flat with reset cooldown.",
        "Drawdown uses five-minute close marks, not intrabar liquidation equity.",
        "Last test quarter is incomplete; coverage ends 2026-09-25.",
        "Forced winner is a comparator, not an approved deployment policy.",
    ]
    dest=Path(output); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2,allow_nan=False))
    lines=["# Revbot walk-forward replay", "", __doc__, "",
           "| Policy | Round-trip cost | Trades | Return | Profit factor | Marked drawdown |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for policy, scenarios in report["summary"].items():
        for cost, m in scenarios.items():
            pf="n/a" if m["profit_factor"] is None else f'{m["profit_factor"]:.3f}'
            lines.append(f'| {policy} | {cost} bps | {m["trades"]} | {m["return_pct"]:.3f}% | {pf} | {m["max_drawdown_pct"]:.3f}% |')
    lines += ["", "## Test folds at 8 bps", "",
              "| Test start | Test end (exclusive) | Forced choice | Baseline return | Forced return | Qualified choice |",
              "| --- | --- | --- | ---: | ---: | --- |"]
    for f in report["folds"]:
        b=f["results"]["baseline"]["8"]["return_pct"]
        w=f["results"]["forced_selection"]["8"]["return_pct"]
        lines.append(f'| {f["test_start"]} | {f["test_end_exclusive"]} | {f["choices"]["forced_selection"] or "cash"} | {b:.3f}% | {w:.3f}% | {f["choices"]["qualified_selection"] or "cash"} |')
    lines += ["", "## Limits", ""] + ["- "+s for s in report["limitations"]]
    lines += ["", "No settings were promoted and no orders were submitted.", "",
              f'Data SHA-256: `{report["data_sha256"]}`', ""]
    dest.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps(report["summary"],indent=2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("--output",default="state/audit_20260928/walkforward.json")
    a=p.parse_args()
    run(a.csv,a.output)
