"""One-command gated sweep: fetch -> holdout split -> reference sweep -> verdict.

Ties the pipeline together so you never write glue: it fetches bars per symbol,
splits each into a research head and a sacred holdout tail, runs the flush-bounce
reference sweep on both, pools per config, and runs the whole thing through
research.pipeline.evaluate_sweep -- printing a DEPLOY-CANDIDATE / REJECT verdict
with the evidence (deflated Sharpe, fold robustness, MC drawdown, cost headroom,
holdout). Swap in the VectorBT engine for a far bigger grid; the gating is the same.

Usage (on a machine with Alpaca creds in .env):
    python -m research.run --universe watchlist --days 365
    python -m research.run MU ASTS WDC --flush 0.03 0.05 0.07 --rsi 30 35 40
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .engines.reference import sweep
from .pipeline import evaluate_sweep, PipelineResult

UNIVERSES = {
    "watchlist": ["ASTS", "MU", "AMD", "NVDA", "SMCI", "META", "APP", "ARM", "CRWD",
                  "MSFT", "LRCX", "FCX", "OXY", "CLF", "HIMS", "WDC", "COIN", "ADI",
                  "AMAT", "TSLA", "IONQ"],
    "keepers": ["ARM", "CRWD", "MU", "LRCX"],
}


def run_gated_sweep(fetch_fn, symbols, start, end, timeframe,
                    flush_grid, rsi_grid, drop_window=3, holdout_frac=0.25,
                    min_bars=80) -> PipelineResult:
    """Fetch each symbol via ``fetch_fn(sym, start, end, timeframe)``, split a
    holdout tail, sweep both, pool per config, and gate. ``fetch_fn`` injected so
    the core is testable without a broker."""
    if not 0 < holdout_frac < 1:
        raise ValueError("holdout_frac must be in (0, 1)")
    frames = {}
    for sym in sorted(set(symbols)):
        try:
            bars = fetch_fn(sym, start, end, timeframe)
        except Exception as e:
            print(f"  # {sym}: {type(e).__name__}")
            continue
        if bars is None or len(bars) < min_bars:
            continue
        bars = bars.copy()
        if "date" in bars:
            clock = pd.DatetimeIndex(pd.to_datetime(bars["date"], utc=True))
        elif isinstance(bars.index, pd.DatetimeIndex):
            clock = pd.to_datetime(bars.index, utc=True)
        else:
            # Synthetic fixtures only; real research needs dated bars.
            clock = pd.to_datetime(np.arange(len(bars)), unit="D", utc=True)
        if clock.hasnans or clock.has_duplicates or not clock.is_monotonic_increasing:
            raise ValueError(f"{sym}: timestamps must be unique and increasing")
        frames[sym] = (bars.reset_index(drop=True), clock)
    if not frames:
        return evaluate_sweep({}, {})
    # A single calendar boundary for ALL symbols: per-symbol row fractions
    # leak later dates into research when histories have unequal coverage.
    dates = sorted({t for _, clock in frames.values() for t in clock})
    boundary = dates[min(max(1, int(len(dates)*(1-holdout_frac))), len(dates)-1)]
    research, holdout = defaultdict(list), defaultdict(list)
    for sym, (bars, clock) in frames.items():
        cut = int(clock.searchsorted(boundary))
        if cut < min_bars or len(bars) - cut < 2:
            continue
        # Training outcomes stop at the boundary. Holdout indicators get the
        # causal prefix, but no holdout trades may start in the research head.
        for dest, frame, first in ((research, bars.iloc[:cut], 0), (holdout, bars, cut)):
            for cfg, records in sweep(frame, flush_grid, rsi_grid, drop_window,
                                      start_index=first, return_indices=True).items():
                dest[cfg].extend((clock[int(i)], sym, float(r)) for i, r in records)
    # Event-time pooling, not symbol blocks pretending to be time folds.
    research = {k: np.array([r for _, _, r in sorted(v)]) for k, v in research.items()}
    holdout = {k: np.array([r for _, _, r in sorted(v)]) for k, v in holdout.items()}
    return evaluate_sweep(research, holdout)


def format_report(res: PipelineResult) -> str:
    if res.chosen is None:
        return "  no trades / empty sweep."
    lines = [
        f"  trials swept   : {res.n_trials}",
        f"  best config    : {res.chosen}",
        f"  research Sharpe: {res.research_sharpe:.3f}   deflated: {res.deflated_sharpe:+.3f}"
        f"  (gate: {'PASS' if res.passed_gate else 'fail'})",
        f"  fold robust    : {res.robust}  folds={[round(s,2) for s in res.fold_sharpes]}",
        f"  breakeven cost (additional bps) : {res.breakeven_bps:.1f} bps",
        f"  additional cost stress : {_fmt_cost(res.cost)}",
        f"  holdout        : n={res.holdout.get('n',0)} mean={res.holdout.get('mean',0)*100:.3f}% "
        f"PF={res.holdout.get('pf',0):.2f}",
        f"  MC reshuffle   : prob_neg={res.mc.get('prob_negative',0):.2f} "
        f"maxDD_p95={res.mc.get('maxdd_p95',0)*100:.1f}%",
        "",
        f"  VERDICT: {res.verdict}",
    ]
    return "\n".join(lines)


def _fmt_cost(cost: dict) -> str:
    """Net mean / PF at each round-trip bps — the cost-fragility read. A daily-
    turnover basket with a thin breakeven dies here long before the regime gate
    matters."""
    if not cost:
        return "(none)"
    parts = []
    for b in sorted(cost):
        c = cost[b]
        parts.append(f"@{int(b)}bps PF={c.get('pf', 0):.2f}/{c.get('mean', 0) * 100:+.3f}%")
    return "  ".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description="Gated flush-bounce sweep (research.pipeline)")
    p.add_argument("symbols", nargs="*", help="symbols (overrides --universe)")
    p.add_argument("--universe", choices=list(UNIVERSES), default="watchlist")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--end", default=None)
    p.add_argument("--timeframe", default="5Min")
    p.add_argument("--flush", type=float, nargs="*", default=[0.03, 0.05, 0.07])
    p.add_argument("--rsi", type=float, nargs="*", default=[30, 35, 40])
    p.add_argument("--drop-window", type=int, default=3)
    p.add_argument("--holdout", type=float, default=0.25)
    args = p.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    from run_real_backtest import fetch_alpaca_bars   # guarded: needs alpaca + creds

    symbols = [s.upper() for s in args.symbols] if args.symbols else UNIVERSES[args.universe]
    end = datetime.strptime(args.end, "%Y-%m-%d") if args.end else datetime.now()
    start = (end - timedelta(days=args.days)).strftime("%Y-%m-%d")
    end_s = end.strftime("%Y-%m-%d")
    print(f"Gated flush-bounce sweep | {len(symbols)} symbols | {start}->{end_s} | "
          f"{args.timeframe} | flush={args.flush} rsi={args.rsi} | holdout={args.holdout:.0%}")
    res = run_gated_sweep(fetch_alpaca_bars, symbols, start, end_s, args.timeframe,
                          args.flush, args.rsi, args.drop_window, args.holdout)
    print("\n" + format_report(res))


if __name__ == "__main__":
    main()
