# ETF candidate protocol, frozen before fetching candidate data

Objective: determine whether lower-turnover, long/cash ETF strategies can survive
realistic costs more consistently than the tested AAPL intraday reversion.
This is a research candidate, not a claim of profitability or permission to trade.

Universe fixed before fetching: SPY QQQ IWM DIA XLF XLE XLV XLI XLP XLU XLK XLY XLB.
These broad/sector ETFs predate the research window. No per-symbol winners selected.
Daily SIP bars, split adjusted, 2020-01-01 through 2026-09-28. Cash distributions
are not credited: price-return simulation, benchmark on the same basis.

Three fixed models, no threshold sweep:
1. Pullback: SPY and instrument above their 200-day EMA; instrument EMA50 above
   EMA200; 2-day RSI below 15 and close below SMA5. Exit next open after close
   recovers SMA5, or after 10 sessions. Stop 2 ATR from signal close.
2. Breakout: same trend gate; close exceeds the preceding 20-day high. Exit
   next open after close falls below EMA20, or after 40 sessions. Stop 2.5 ATR;
   trail at highest observed close minus 3 entry ATR, active next session.
3. Regime switch: breakout only when instrument ADX >= 25; pullback when ADX < 25.

Risk-on additionally requires at least 40% of the fixed universe above EMA200
and SPY ATR/price <= 3%. Missing benchmark data blocks new entries.
Only next-open fills; skip gaps beyond signal close + 0.5 ATR or below stop.
One position per symbol; max 3 positions; max 20% notional each, 60% aggregate,
0.25% planned equity risk per entry and 0.75% initial-stop portfolio heat.
No leverage, short selling, or intrabar trailing updates. Stops model adverse
gaps at the opening price; costs charged at 8/16/24 bps round trip. Rank candidates
by signal strength, deterministic symbol tie-break. Mark portfolio equity daily.

Research training 2020-2024; validation 2025; final holdout 2026-01-01 through
2026-09-25. September 28 data is only the current-condition snapshot.
Walk-forward: trailing 24 months training, next six months testing, 2022-2025.
Train selection: positive net return at 16 bps and >= 30 completed trades;
rank eligible models by net return / absolute marked drawdown. Otherwise cash.
After selection, evaluate the selected model once on final holdout at all costs.
No deployment unless selection survives validation and holdout cost stress,
with adequate sample counts; statistical and broker-forward validation remain
necessary. Report fixed-model results as well as selection and passive controls.

Overnight acceptance is pending user preference. The daily study is useful
research either way and does not alter the existing intraday bot or place orders.

## Iteration 2: structural diagnostic (not fresh holdout evidence)

The original breakout candidate lost in 2025 and the adaptive selector failed
walk-forward. Test a simpler fixed monthly allocation rather than repeatedly
optimizing entry thresholds. This alternative was specified AFTER observing
those results; every reused window is now exploratory, including 2026.

At the first trading open of each month, allocate equally across the fixed
13-name universe, leaving an instrument's allocation in cash unless it is
above EMA200. Market gate is unchanged. Aggregate target exposure is the lesser
of 60% and 10% annual volatility target divided by trailing 60-session SPY
volatility. Allocate that budget / 13 per eligible ETF, without concentrating
unused weight in winners. Regime failure exits at the following open.
A 5% marked portfolio drawdown schedules liquidation at next open and a
20-session pause; on expiry reset the reference peak to current cash equity.
No intraday stops: overnight gaps can exceed that drawdown trigger. No leverage.
Cost model: half the round-trip bps on each traded dollar at each execution.
Cash earns zero and distributions are omitted consistently with benchmarks.
Test at 8/16/24 bps, no parameter search or auto-promotion. A return from market
exposure is not evidence of alpha. This is a research/shadow bot, not deployment.
