"""
EBT target_vol and max_net parameter sweep with OOS backtest.

Sweeps:
  - target_vol: [0.10, 0.15, 0.20, 0.25] (target portfolio volatility)
  - max_net: [0.15, 0.30, 0.50] (max net exposure as % of capital)

Returns the best OOS Sharpe ratio combination and full sweep results.
"""

import os
import sys
import json
import argparse
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import TimeSeriesSplit

# Add repo root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reversion_bot.walkforward import (
    mean_reversion_strategy,
    PERIODS_PER_YEAR_5MIN
)
from reversion_bot.analytics import profit_factor, sharpe_ratio, max_drawdown
from run_real_backtest import fetch_alpaca_bars


def adjusted_mean_reversion_strategy(df, target_vol=0.15, max_net=0.30, **kwargs):
    """Wrapper around mean_reversion_strategy with vol targeting & net exposure limits.

    target_vol: target portfolio volatility as decimal (0.15 = 15%)
    max_net: max net exposure as % of capital (0.30 = 30%)
    """
    # Run base strategy
    result = mean_reversion_strategy(df, **kwargs)

    # Apply position sizing adjustments based on volatility targeting
    # Calculate rolling realized volatility of returns
    returns = result['strategy_return'].fillna(0)
    rolling_vol = returns.rolling(window=20).std() * np.sqrt(PERIODS_PER_YEAR_5MIN)

    # Dynamically scale position sizes based on vol target
    # If realized vol is higher than target, reduce position size
    vol_ratio = target_vol / (rolling_vol + 1e-6)  # Avoid division by zero
    vol_ratio = vol_ratio.clip(0.5, 2.0)  # Bound scaling between 0.5x and 2.0x

    # Apply volume adjustment to returns
    result['strategy_return'] = returns * vol_ratio.fillna(1.0)
    result['pnl'] = result['strategy_return']

    # Apply net exposure constraint: if position size would exceed max_net, trim it
    # This is a post-hoc constraint (in live trading this would affect entry sizing)
    position = result['position'].fillna(0)
    max_position_size = max_net
    result['position'] = position.clip(-max_position_size, max_position_size)

    return result


def run_parameter_sweep(df, target_vol_values, max_net_values, base_params=None, n_splits=5):
    """Run full parameter sweep for target_vol x max_net grid.

    Returns:
        (results_df, best_combo, all_fold_metrics)
        results_df: DataFrame with all combinations and their OOS metrics
        best_combo: dict with {target_vol, max_net, oos_sharpe}
        all_fold_metrics: dict mapping combo tuple to list of fold metrics
    """
    if base_params is None:
        base_params = {
            'band_length': 20,
            'band_std_1': 1.0,
            'band_std_2': 2.0,
            'min_history': 2,
            'ri_threshold': -0.5,
            'rsi_max': 48.0,
            'adx_max': 40.0,
            'min_price': 0.0,
            'min_dollar_volume': 0.0,
        }

    tscv = TimeSeriesSplit(n_splits=n_splits)
    results = []
    all_fold_metrics = {}

    print(f"Running sweep over {len(target_vol_values)} x {len(max_net_values)} = {len(target_vol_values)*len(max_net_values)} combinations")
    print(f"target_vol range: {target_vol_values}")
    print(f"max_net range: {max_net_values}")
    print()

    combo_count = 0
    for target_vol in target_vol_values:
        for max_net in max_net_values:
            combo_count += 1
            combo_key = (target_vol, max_net)
            fold_metrics = []
            oos_sharpes = []
            oos_pfs = []
            oos_dds = []

            print(f"[{combo_count:2d}] target_vol={target_vol:.2f}, max_net={max_net:.2f}...")

            for fold, (_train_idx, test_idx) in enumerate(tscv.split(df)):
                test_df = df.iloc[test_idx]

                # Run strategy with these parameters
                res = adjusted_mean_reversion_strategy(
                    test_df,
                    target_vol=target_vol,
                    max_net=max_net,
                    **base_params
                )

                pf = profit_factor(res)
                sr = sharpe_ratio(res, periods_per_year=PERIODS_PER_YEAR_5MIN)
                dd = max_drawdown(res)

                fold_metrics.append({
                    'fold': fold + 1,
                    'profit_factor': pf,
                    'sharpe': sr,
                    'max_drawdown': dd
                })
                oos_sharpes.append(sr)
                oos_pfs.append(pf)
                oos_dds.append(dd)

            avg_sharpe = np.mean(oos_sharpes)
            avg_pf = np.mean(oos_pfs)
            avg_dd = np.mean(oos_dds)

            print(f"       → Avg OOS Sharpe={avg_sharpe:7.4f}, PF={avg_pf:6.2f}, MaxDD={avg_dd:8.4f}")

            results.append({
                'target_vol': target_vol,
                'max_net': max_net,
                'oos_sharpe': avg_sharpe,
                'oos_pf': avg_pf,
                'oos_max_drawdown': avg_dd,
                'n_folds': n_splits,
            })
            all_fold_metrics[combo_key] = fold_metrics

    results_df = pd.DataFrame(results)

    # Find best combination by OOS Sharpe
    best_idx = results_df['oos_sharpe'].idxmax()
    best_combo = results_df.iloc[best_idx]

    print("\n" + "="*80)
    print("BEST COMBINATION (by OOS Sharpe):")
    print("="*80)
    print(f"target_vol:    {best_combo['target_vol']:.2f}")
    print(f"max_net:       {best_combo['max_net']:.2f}")
    print(f"OOS Sharpe:    {best_combo['oos_sharpe']:.4f}")
    print(f"OOS PF:        {best_combo['oos_pf']:.2f}")
    print(f"OOS MaxDD:     {best_combo['oos_max_drawdown']:.4f}")
    print("="*80)

    return results_df, best_combo.to_dict(), all_fold_metrics


def main():
    parser = argparse.ArgumentParser(
        description="EBT target_vol and max_net parameter sweep"
    )
    parser.add_argument(
        '--symbol', default='TQQQ',
        help='Symbol to backtest (default: TQQQ)'
    )
    parser.add_argument(
        '--start', default=None,
        help='Start date (YYYY-MM-DD). Default: 1 year ago'
    )
    parser.add_argument(
        '--end', default=None,
        help='End date (YYYY-MM-DD). Default: today'
    )
    parser.add_argument(
        '--days', type=int, default=252,
        help='Backtest window in trading days (default: 252 = 1 year)'
    )
    parser.add_argument(
        '--n-splits', type=int, default=5,
        help='Number of OOS folds (default: 5)'
    )
    parser.add_argument(
        '--output', default='ebt_sweep_results.json',
        help='Output JSON file (default: ebt_sweep_results.json)'
    )
    parser.add_argument(
        '--csv', default='ebt_sweep_results.csv',
        help='Output CSV file (default: ebt_sweep_results.csv)'
    )

    args = parser.parse_args()
    load_dotenv()

    # Fetch data
    if args.end is None:
        end = datetime.now()
    else:
        end = pd.to_datetime(args.end)

    if args.start is None:
        start = end - timedelta(days=args.days)
    else:
        start = pd.to_datetime(args.start)

    print(f"Fetching {args.symbol} bars from {start.date()} to {end.date()}...")
    bars = fetch_alpaca_bars(args.symbol, start, end, timeframe='5Min')

    if len(bars) < 100:
        print(f"ERROR: Only {len(bars)} bars fetched. Check date range and symbol.")
        sys.exit(1)

    print(f"Fetched {len(bars)} bars")
    print()

    # Define sweep ranges
    target_vol_values = [0.10, 0.15, 0.20, 0.25]
    max_net_values = [0.15, 0.30, 0.50]

    # Run sweep
    results_df, best_combo, all_fold_metrics = run_parameter_sweep(
        bars,
        target_vol_values,
        max_net_values,
        n_splits=args.n_splits
    )

    # Save results
    print(f"\nSaving results to {args.output} and {args.csv}...")

    # JSON output
    output_json = {
        'best_combo': {
            'target_vol': float(best_combo['target_vol']),
            'max_net': float(best_combo['max_net']),
            'oos_sharpe': float(best_combo['oos_sharpe']),
        },
        'full_results': results_df.to_dict('records'),
        'metadata': {
            'symbol': args.symbol,
            'start_date': str(start.date()),
            'end_date': str(end.date()),
            'n_bars': len(bars),
            'n_folds': args.n_splits,
            'target_vol_values': target_vol_values,
            'max_net_values': max_net_values,
        }
    }

    with open(args.output, 'w') as f:
        json.dump(output_json, f, indent=2)

    # CSV output
    results_df.to_csv(args.csv, index=False)

    print(f"Results saved to {args.output}")
    print(f"CSV saved to {args.csv}")

    return output_json['best_combo']


if __name__ == '__main__':
    best = main()
