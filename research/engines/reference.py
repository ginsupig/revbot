"""Reference flush-bounce sweep (pure numpy) — the canonical, testable engine.

Hypothesis (the MU/ASTS/WDC question): does a stock bounce after an N-bar flush
of >= flush_pct while oversold? Sweeps flush_pct x rsi_max, exits with the
validated ATR bracket + trailing stop, and returns per-config trade returns for
the orchestrator to gate. The VectorBT template mirrors this far faster.
"""
from __future__ import annotations

import itertools

import numpy as np

from reversion_bot.indicators import calculate_rsi, calculate_atr

ATR_FLOOR_PCT = 0.0035
COST_PCT = 0.0008
EXIT = dict(stop=1.20, target=3.50, trail=1.50, hold=78)
COOLDOWN, LOSS_COOLDOWN = 6, 18


def flush_bounce_signals(bars, flush_pct: float, drop_window: int, rsi_max: float):
    """Bool array: a >= ``flush_pct`` drop over ``drop_window`` bars while RSI<=rsi_max."""
    close = bars["close"].astype(float)
    rsi = calculate_rsi(bars)
    drop = close / close.shift(drop_window) - 1.0
    return ((drop <= -abs(flush_pct)) & (rsi <= rsi_max)).fillna(False).to_numpy()


def _trade_returns(high, low, close, atr_arr, signal_idx, exit,
                   open_arr=None, entry_lag=0, return_indices=False):
    from .fills import long_exit
    out = []
    last_exit = -10 ** 9
    last_loss = False
    for i in sorted(set(signal_idx)):
        cd = LOSS_COOLDOWN if last_loss else COOLDOWN
        if i - last_exit <= cd:
            continue
        result = long_exit(high, low, close, atr_arr, i, exit, open_arr, entry_lag)
        if result is None:
            continue
        last_exit, gross = result
        net = gross - COST_PCT
        out.append((last_exit, net) if return_indices else net)
        last_loss = net < 0
    return out


def sweep(bars, flush_grid, rsi_grid, drop_window: int = 3, exit=EXIT, entry_lag=1,
          start_index=0, return_indices=False) -> dict:
    """``{config_key: per_trade_returns}`` over the flush_pct x rsi_max grid."""
    high = bars["high"].astype(float).to_numpy()
    low = bars["low"].astype(float).to_numpy()
    close = bars["close"].astype(float).to_numpy()
    atr_arr = calculate_atr(bars).to_numpy()
    out = {}
    for fp, rm in itertools.product(flush_grid, rsi_grid):
        idx = np.flatnonzero(flush_bounce_signals(bars, fp, drop_window, rm))
        idx = idx[idx >= start_index]
        out[f"flush{fp:g}_rsi{rm:g}"] = np.asarray(
            _trade_returns(high, low, close, atr_arr, idx, exit,
                           bars["open"].astype(float).to_numpy(), entry_lag, return_indices), dtype=float)
    return out
