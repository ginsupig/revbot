"""Revbot backtest using Alpaca historical bars (no rate limits).

Fetches daily bars for leveraged ETFs from Alpaca, runs mean-reversion strategy,
reports per-ticker + portfolio metrics.
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

from reversion_bot.walkforward import mean_reversion_strategy
from reversion_bot.analytics import profit_factor, sharpe_ratio, max_drawdown

UNIVERSE = ["TQQQ", "SOXL", "TECL", "NVDL", "TSLL", "AAPU", "METU", "GGLL", "MSFU", "AMZU"]
PARAMS = dict(band_length=20, band_std_1=1.0, band_std_2=2.0, rsi_max=48.0, adx_max=40.0)


def get_alpaca_bars(ticker: str, start_date: datetime, end_date: datetime) -> pd.DataFrame | None:
    """Fetch daily bars from Alpaca REST API."""
    try:
        from alpaca_trade_api import REST
        key = os.getenv("APCA_API_KEY_ID")
        secret = os.getenv("APCA_API_SECRET_KEY")
        base_url = os.getenv("APCA_API_BASE_URL")

        if not key or not secret:
            print(f"  [error] Missing Alpaca credentials")
            return None

        client = REST(key, secret, base_url or "https://api.alpaca.markets")
        bars = client.get_barset(ticker, "day", start=start_date.date().isoformat(),
                                 end=end_date.date().isoformat(), limit=10000)

        if ticker not in bars or len(bars[ticker]) == 0:
            return None

        data = []
        for bar in bars[ticker]:
            data.append({
                "date": bar.t,
                "open": bar.o,
                "high": bar.h,
                "low": bar.l,
                "close": bar.c,
                "volume": bar.v,
            })

        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    except Exception as e:
        print(f"  [alpaca error] {e}")
        return None


def trade_stats(res: pd.DataFrame) -> tuple[int, float]:
    """Count entries and win rate over completed holding stretches."""
    pos = res["position"].fillna(0).to_numpy()
    sig = (res["signal"] == 1).to_numpy()
    entries = int(sig.sum())
    rets, cur, holding = [], 0.0, False
    sr = res["strategy_return"].fillna(0).to_numpy()
    for i in range(len(res)):
        if pos[i] == 1:
            cur += sr[i]; holding = True
        elif holding:
            rets.append(cur); cur = 0.0; holding = False
    if holding:
        rets.append(cur)
    win = (np.mean([r > 0 for r in rets]) * 100) if rets else float("nan")
    return entries, win


def run(days: int = 730) -> pd.DataFrame:
    """Run backtest on Alpaca bars for period."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    rows, curves = [], {}

    print(f"[backtest] Fetching {len(UNIVERSE)} leveraged ETFs from Alpaca ({start_date.date()} to {end_date.date()})")
    print()

    for i, t in enumerate(UNIVERSE):
        print(f"  {i+1:2d}. {t:8s}...", end=" ", flush=True)

        # Fetch bars from Alpaca
        df = get_alpaca_bars(t, start_date, end_date)
        if df is None or len(df) < 60:
            print(f"SKIP (bars={0 if df is None else len(df)})")
            rows.append(dict(ticker=t, bars=0 if df is None else len(df), note="insufficient data"))
            continue

        print(f"OK ({len(df):4d} bars)", end="", flush=True)

        # Run strategy
        try:
            res = mean_reversion_strategy(df, **PARAMS)
            res["strategy_return"] = res["strategy_return"].fillna(0)
            eq = (1 + res["strategy_return"]).cumprod()
            curves[t] = pd.Series(eq.to_numpy(), index=df["date"])

            bh = df["close"].iloc[-1] / df["close"].iloc[0] - 1
            entries, win = trade_stats(res)

            pf = profit_factor(res)
            sharpe = sharpe_ratio(res)
            mdd = max_drawdown(res)

            print(f" → {entries:3d} trades, PF={pf:.2f}, Sharpe={sharpe:.2f}")

            rows.append(dict(
                ticker=t, bars=len(df), trades=entries, win_rate=round(win, 1),
                strat_ret=round((eq.iloc[-1] - 1) * 100, 1),
                buyhold_ret=round(bh * 100, 1),
                pf=round(pf, 2),
                sharpe=round(sharpe, 2),
                max_dd=round(mdd * 100, 1),
            ))
        except Exception as e:
            print(f" [ERROR] {e}")
            rows.append(dict(ticker=t, bars=len(df), note=f"backtest error: {str(e)[:40]}"))

    table = pd.DataFrame(rows)

    # Equal-weight portfolio
    if curves:
        port = pd.concat([c.pct_change().fillna(0) for c in curves.values()], axis=1).mean(axis=1)
        port_eq = (1 + port).cumprod()
        port_res = pd.DataFrame({"strategy_return": port.to_numpy(), "pnl": port.to_numpy()})
        table = pd.concat([table, pd.DataFrame([dict(
            ticker="PORTFOLIO(eq-wt)", bars=len(port_eq), trades=int(table["trades"].sum()),
            win_rate=np.nan,
            strat_ret=round((port_eq.iloc[-1] - 1) * 100, 1), buyhold_ret=np.nan,
            pf=round(profit_factor(port_res), 2), sharpe=round(sharpe_ratio(port_res), 2),
            max_dd=round(max_drawdown(port_res) * 100, 1),
        )])], ignore_index=True)
        curves["PORTFOLIO"] = port_eq

    # Chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6))
        for name, c in curves.items():
            lw = 3 if name == "PORTFOLIO" else 1
            ax.plot(c.index, c.to_numpy(), label=name, linewidth=lw,
                    color="black" if name == "PORTFOLIO" else None)
        ax.set_title(f"Leveraged universe — mean-reversion backtest (Alpaca bars, {days}d)")
        ax.set_ylabel("Growth of $1 (strategy)"); ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig("backtest_equity.png", dpi=120)
        print("\nsaved chart -> backtest_equity.png")
    except Exception as e:
        print(f"(chart skipped: {e})")

    return table


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 730
    tbl = run(days)
    pd.set_option("display.width", 140, "display.max_columns", 20)
    print(f"\n=== Leveraged universe backtest (Alpaca bars, {days}d) ===")
    print(tbl.to_string(index=False))
    print()

    # Summary stats
    trades_col = tbl["trades"]
    pf_col = tbl["pf"]
    sharpe_col = tbl["sharpe"]
    print(f"Summary:")
    print(f"  Total trades: {trades_col.sum()}")
    print(f"  Avg PF: {pf_col.mean():.2f}")
    print(f"  Avg Sharpe: {sharpe_col.mean():.2f}")
