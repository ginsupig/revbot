"""Parameter sweep: leverage (1.0, 1.5, 2.0) x mean_revert_days (3, 5, 10).

Runs the mean-reversion backtest with different leverage multipliers and
mean-reversion lookback periods. Reports the best Sharpe ratio combination.
Uses synthetic price data with pronounced mean-reversion patterns.
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from itertools import product
import json

from reversion_bot.walkforward import mean_reversion_strategy
from reversion_bot.analytics import profit_factor, sharpe_ratio, max_drawdown

LEVERAGE_VALUES = [1.0, 1.5, 2.0]
MEAN_REVERT_DAYS = [3, 5, 10]

# Convert mean_revert_days to band_length parameter
BAND_LENGTH_MAP = {
    3: 12,   # ~3 trading days
    5: 20,   # ~5 trading days
    10: 40,  # ~10 trading days
}


def generate_synthetic_data(n_bars: int = 2000, seed: int = None) -> pd.DataFrame:
    """Generate synthetic 5-min price data with pronounced mean-reversion patterns."""
    if seed is not None:
        np.random.seed(seed)

    # Create a price series with multiple mean-reverting regimes
    close = []
    current = 100.0

    # Generate 5-min bars (2000 bars = ~7 trading days at 78 bars/day RTH)
    for i in range(n_bars):
        # Create regime-switching: 100-bar mean-reversion cycles
        regime = (i // 100) % 3

        if regime == 0:  # Downtrend with bounce
            cycle_pos = (i % 100) / 100.0
            shock = -5.0 * (1 - np.exp(-2 * cycle_pos))
        elif regime == 1:  # Uptrend with pullback
            cycle_pos = (i % 100) / 100.0
            shock = 5.0 * (1 - np.exp(-2 * cycle_pos))
        else:  # Range-bound with reversions
            cycle_pos = (i % 100) / 100.0
            shock = 8.0 * np.sin(2 * np.pi * cycle_pos)

        noise = np.random.randn() * 0.3
        current = current + shock / 100 + noise
        close.append(current)

    close = np.array(close)

    # OHLCV
    volume = np.random.randint(10000, 100000, n_bars)
    open_ = close + np.random.normal(0, 0.2, n_bars)
    high = np.maximum(open_, close) + np.abs(np.random.normal(0, 0.4, n_bars))
    low = np.minimum(open_, close) - np.abs(np.random.normal(0, 0.4, n_bars))

    # Ensure OHLC structure: low <= open,close <= high
    high = np.maximum(high, np.maximum(open_, close)) + 0.05
    low = np.minimum(low, np.minimum(open_, close)) - 0.05

    # 5-minute bars starting from 2022-01-03 09:30 CT (market open)
    # Each trading day has 78 5-min bars (9:30-16:00 ET = 8:30-15:00 CT)
    dates = pd.date_range(start="2022-01-03 09:30:00", periods=n_bars, freq="5min", tz="US/Central")

    df = pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })
    return df


def apply_leverage(returns: pd.Series, leverage: float) -> pd.Series:
    """Apply leverage multiplier to strategy returns."""
    return returns * leverage


def run_sweep() -> dict:
    """Run parameter sweep and return best result."""
    results = []

    # Generate synthetic data for multiple "assets"
    num_assets = 3
    data_cache = {}
    for i in range(num_assets):
        df = generate_synthetic_data(n_bars=800, seed=42 + i)
        data_cache[f"Asset{i+1}"] = df

    if not data_cache:
        print("ERROR: No price data generated")
        return {"error": "No data"}

    print(f"Generated {len(data_cache)} synthetic assets with mean-reversion patterns")
    print(f"Testing {len(LEVERAGE_VALUES)} leverage x {len(MEAN_REVERT_DAYS)} days = {len(LEVERAGE_VALUES) * len(MEAN_REVERT_DAYS)} combinations\n")

    # Sweep all combinations
    for leverage, days in product(LEVERAGE_VALUES, MEAN_REVERT_DAYS):
        band_length = BAND_LENGTH_MAP[days]

        # Backtest on each ticker
        all_returns = []
        all_pnl = []

        for ticker, df in data_cache.items():
            # Run strategy with band_length tuned to mean_revert_days
            res = mean_reversion_strategy(
                df,
                band_length=band_length,
                band_std_1=1.0,
                band_std_2=2.0,
                rsi_max=48.0,
                adx_max=40.0
            )

            # Apply leverage multiplier
            res["strategy_return"] = apply_leverage(res["strategy_return"], leverage)
            res["pnl"] = res["strategy_return"]

            all_returns.append(res["strategy_return"])
            all_pnl.append(res["pnl"])

        # Aggregate portfolio return (equal-weight)
        if all_returns:
            portfolio_return = pd.concat(all_returns, axis=1).mean(axis=1)
            portfolio_df = pd.DataFrame({
                "strategy_return": portfolio_return.to_numpy(),
                "pnl": portfolio_return.to_numpy()
            })

            try:
                pf = profit_factor(portfolio_df)
                sr = sharpe_ratio(portfolio_df, periods_per_year=252)
                dd = max_drawdown(portfolio_df)

                # Calculate total return
                eq = (1 + portfolio_return).cumprod()
                total_return = (eq.iloc[-1] - 1) * 100

                result = {
                    "leverage": leverage,
                    "mean_revert_days": days,
                    "band_length": band_length,
                    "profit_factor": round(pf, 2),
                    "sharpe": round(sr, 4),
                    "max_drawdown": round(dd * 100, 2),
                    "total_return_pct": round(total_return, 2),
                }
                results.append(result)

                print(f"Leverage={leverage:.1f}x, Days={days:2d} (band={band_length:2d}): "
                      f"Sharpe={sr:.4f}, PF={pf:.2f}, Return={total_return:.1f}%, MaxDD={dd*100:.2f}%")
            except Exception as e:
                print(f"Leverage={leverage:.1f}x, Days={days:2d}: ERROR - {e}")

    # Find best by Sharpe
    if results:
        best = max(results, key=lambda x: x["sharpe"])
        print(f"\n{'='*80}")
        print(f"BEST COMBINATION (by Sharpe ratio):")
        print(f"  Leverage: {best['leverage']:.1f}x")
        print(f"  Mean Revert Days: {best['mean_revert_days']}")
        print(f"  Sharpe Ratio: {best['sharpe']:.4f}")
        print(f"  Profit Factor: {best['profit_factor']:.2f}")
        print(f"  Max Drawdown: {best['max_drawdown']:.2f}%")
        print(f"  Total Return: {best['total_return_pct']:.2f}%")
        print(f"{'='*80}\n")

        return {
            "leverage": best["leverage"],
            "days": best["mean_revert_days"],
            "sharpe": best["sharpe"],
            "all_results": results
        }

    return {"error": "No results"}


if __name__ == "__main__":
    result = run_sweep()

    # Save detailed results to JSON
    with open("sweep_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"Detailed results saved to sweep_results.json")

    # Print structured output for the caller
    if "error" not in result:
        print(f"\nFinal Answer:")
        print(f"  leverage: {result['leverage']}")
        print(f"  days: {result['days']}")
        print(f"  sharpe: {result['sharpe']}")
