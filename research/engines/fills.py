"""Causal long-bracket bar simulation shared by research engines.

Stops active at the start of a bar are checked before that bar can tighten
its trail. Gap stops fill at the worse opening price; ambiguous bars hit the
stop first. These are OHLC approximations, not a queue/fill guarantee.
"""
from __future__ import annotations

import math


def long_exit(high, low, close, atr, signal_i, config, opens=None, entry_lag=0):
    if entry_lag not in (0, 1):
        raise ValueError("entry_lag must be 0 or 1")
    if entry_lag and opens is None:
        raise ValueError("next-open execution requires open prices")
    if int(config["hold"]) < 1:
        raise ValueError("hold must be positive")
    ei = signal_i + entry_lag
    if ei >= len(close) or (entry_lag == 0 and ei == len(close) - 1):
        return None
    entry = float(opens[ei] if entry_lag else close[ei])
    a = float(atr[signal_i])
    if not math.isfinite(entry) or entry <= 0 or not math.isfinite(a) or a <= 0:
        return None
    a = max(a, entry * 0.0035)
    stop = entry - config["stop"] * a
    target = entry + config["target"] * a
    trail = config.get("trail", 0) * a
    highest = entry  # the signal bar's high happened BEFORE a close entry
    first = ei if entry_lag else ei + 1
    end = min(first + int(config["hold"]) - 1, len(close) - 1)
    for j in range(first, end + 1):
        opening = float(opens[j]) if opens is not None else None
        if opening is not None and opening <= stop:
            return j, opening / entry - 1.0
        if opening is not None and opening >= target:
            return j, target / entry - 1.0  # conservative limit fill
        if low[j] <= stop:
            return j, stop / entry - 1.0
        if high[j] >= target:
            return j, target / entry - 1.0
        highest = max(highest, high[j])
        if trail > 0:
            stop = max(stop, highest - trail)  # active NEXT bar
    return end, float(close[end]) / entry - 1.0  # account for terminal exposure
