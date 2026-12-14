# ETF bot design and research result - September 28, 2026

## Decision

A working research candidate is implemented. It produced positive historical price returns after costs in the tested development and recent evaluation windows, but it has not established a dependable live edge. The preferred design for further shadow testing is a simple monthly ETF allocation with a trend filter and cash in adverse conditions. Do not confuse historical profitability with superiority to passive exposure: passive benchmarks earned more in the reported windows. No strategy was promoted or connected to order execution.

## Why change the design

The audited AAPL intraday edge disappeared under higher costs. The first new study fixed three models before fetching candidate data: trend-filtered pullbacks, breakouts, and an ADX-based combination. Breakout won 2020-2024 training, then lost 1.82% in 2025 at 16 bps despite making 2.35% in the 2026 selected-model holdout. The adaptive eight-window selector lost 6.54%. That is not acceptable evidence of stable profitability.

The simpler second iteration holds diversified ETF exposure for longer and reduces reliance on precise entry timing. It was designed after inspecting those first results. Therefore its reused 2025 and 2026 results are exploratory, not fresh holdout proof. The full frozen-first-study and second-iteration protocols are in `research/CANDIDATE_PROTOCOL_20260928.md`.

## Candidate rules

- Universe: SPY, QQQ, IWM, DIA, XLF, XLE, XLV, XLI, XLP, XLU, XLK, XLY, XLB. Broad and sector ETFs rather than hindsight-selected winning stocks. These exposures overlap; they are not thirteen independent bets.
- At the first trading open each month, use the preceding completed daily bars to set targets. An ETF must close above its 200-day EMA to receive its allocation.
- Market gate: SPY above its 200-day EMA, SPY ATR/close no greater than 3%, and at least 40% of the fixed universe above its 200-day EMA. Missing benchmark/calendar coverage blocks new allocation.
- Exposure budget: min(60%, 10% / trailing 60-session annualized SPY volatility). Divide that budget by thirteen. Each ineligible ETF retains its share in cash; do not redistribute it to winners.
- Regime failure schedules liquidation at the following open. A 5% marked drawdown schedules liquidation and a 20-session pause, then resets the pause reference peak. This is a trigger, not a maximum-loss guarantee: gaps and repeated loss episodes can cause deeper total drawdown.
- Long or cash only, no leverage. Cash earns zero in the simulation. There are no individual intraday stops in this allocation model. It requires acceptance of overnight exposure.
- Execution model: next-open fills; half the stated round-trip cost charged on every buy and sell dollar. Actual trading would require quotes, order sizing against account holdings, partial-fill reconciliation, ownership tags, calendar checks and stale-data guards. Existing Revbot execution infrastructure is not automatically compatible with this new portfolio policy.

## Measured results

Split-adjusted SIP daily data, 22,009 bars across thirteen ETFs, January 2020 through September 28, 2026. Evaluation ends September 25; September 28 is used only for the current-condition snapshot. Cash distributions are omitted from both strategies and passive controls. Results are cumulative account price returns, not annualized returns.

| Window | Allocation return at 16 bps | Marked drawdown | Return at 24 bps | Average invested at 16 bps |
| --- | ---: | ---: | ---: | ---: |
| 2020-2024 development | +18.04% | -9.52% | +17.62% | 29.6% |
| 2025 reused evaluation | +2.46% | -3.50% | +2.36% | 33.6% |
| 2026 through Sep 25, reused | +1.03% | -3.35% | +0.87% | 40.8% |
| 2022-2025 retrospective replay | +2.94% | -9.49% | +2.53% | 29.7% |

The positive returns were modest, and the 2022-2025 replay had a 9.49% marked drawdown at 16 bps for a 2.94% cumulative return. This is not a high-quality return/drawdown profile by itself. A 60%-invested equal-weight passive ETF basket returned 6.88% in 2025 and 6.70% in the 2026 evaluation, compared with the candidate's 2.46% and 1.03%. Exposure and drawdown differ, so this comparison does not estimate alpha; it prevents mistaking market exposure for a superior trading edge.

## Current conditions, not an order recommendation

The completed September 28 SIP snapshot has SPY at 765.61, versus its 200-day EMA at 722.76. 53.8% of this ETF universe is above its 200-day EMA. The specified market gate is on. The breakout model has no new candidates at this close.

The monthly model currently assigns eligibility to SPY, QQQ, IWM, DIA, XLE, XLV and XLK. At the present volatility cap each has a theoretical 4.615% target, totaling about 32.3%, with the rest in cash. These are conditional targets for a scheduled rebalance, not instructions to buy today; actual holdings, drawdown-pause state and the next completed-bar snapshot must be checked.

Schwab's September 28 morning update flagged oil/yield pressure and the week's inflation and employment releases. That report is context, not a closing-price feed or a mechanical trading signal: [Schwab market update](https://www.schwab.com/learn/story/stock-market-update-open). The numerical snapshot above comes from the cached Alpaca SIP data, retrieved at 2026-09-28T22:18:52.625253+00:00.

## Code and reproducibility

- `reversion_bot/etf_candidate.py`: pure causal signal and allocation-target functions; no broker calls.
- `research/etf_candidate.py`: original portfolio backtests, fixed training selection, eight walk-forward windows, selected-model holdout and current-condition scan.
- `research/etf_allocation.py`: second-iteration allocation replay with transaction costs and a drawdown pause.
- `tests/test_etf_candidate.py`: causal features, prior-high breakout levels, risk caps, missing-data gates, cost/cash accounting, entry-bar stops, gap stops and next-open portfolio liquidation.
- Raw bars, data manifest and complete results: `state/etf_candidate_20260928/`.

```powershell
.venv\Scripts\python.exe -m research.etf_candidate state/etf_candidate_20260928/daily_sip.csv
.venv\Scripts\python.exe -m research.etf_allocation state/etf_candidate_20260928/daily_sip.csv
.venv\Scripts\python.exe -m pytest tests -q
```

## Required evidence before live deployment

The next useful experiment is a frozen forward shadow run using new sessions, recording quotes and intended orders alongside actual next-open/partial-fill outcomes. Historical price-return tests omit dividends, cash yield, halts, quote queues and intraday equity troughs. Correlated ETF trades do not provide independent statistical samples. Overnight permission, broker/account execution constraints and a full portfolio execution implementation are also unresolved. No settings, account orders, active strategy or scheduled task were changed.

## Forward shadow baseline

The frozen shadow ledger was initialized against the September 28, 2026 completed session with $100,000 simulated cash, no positions, and zero forward sessions. It submits no brokerage orders. Research and shadow tracking share reversion_bot/etf_allocation.py. All 691 tests pass; the shared engine reproduces the reported historical returns.

Run from C:\revbot after 16:20 New York time:

    .venv\Scripts\python.exe -m research.etf_shadow --refresh

The ledger is state/etf_shadow/ledger.json. Reruns are idempotent. Code-version changes and revised prior closing marks block updates for review. Allocation begins at a subsequent month boundary, subject to the strategy gates. This command must be run to collect subsequent sessions; no background service or scheduled task was installed. Zero forward sessions means there is no forward profitability evidence yet.
