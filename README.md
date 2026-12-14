# Reversion Bot Production Package

This package hardens the original mean-reversion sketch into a production-oriented strategy module.

## What is included

- `ReversionEngine`: indicator calculation, validation, and entry decisioning
- `RiskManager`: account-risk sizing and bracket price planning
- `AlpacaExecutor`: Alpaca bracket execution wrapper
- `ReversionService`: high-level evaluation service for one symbol
- `run_monte_carlo`: portfolio risk simulation helper
- unit tests for engine, risk, and analytics

## Entry model

A long signal requires all of the following unless disabled in config:

- price inside lower reversion zone: `close <= lb1 and close > lb2`
- normalized reversion index below threshold
- ADX below threshold
- RSI below threshold
- optional reclaim of lower band
- optional bullish close confirmation
- optional volume expansion
- optional VWAP distance guard
- optional higher-timeframe EMA veto
- liquidity, spread, and price floors

## Required dataframe columns

- `open`
- `high`
- `low`
- `close`
- `volume`
- optional `spread_bps`

## Example

```python
import pandas as pd
from reversion_bot.service import ReversionService

svc = ReversionService()
df = pd.read_csv('bars.csv')
result = svc.evaluate_symbol('SPY', df, account_equity=100000)
print(result)
```

## Install

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

## Audit and validation

See [the September 2026 audit](AUDIT_2026-09-28.md) for corrected execution and
research defects, historical diagnostic results, and remaining limitations.
`requirements-audit.lock` records the Python 3.12 Windows environment tested in
that audit. The repository includes session, ownership, open-position,
working-order, trailing-stop and liquidation controls; those controls still
require broker integration and forward observation before production certification.

Current risk plans target the signal moving average. Several legacy backtests
use fixed ATR targets and same-close fills; their profitability estimates do
not validate the current live strategy. The new offline diagnostic is:

```powershell
.venv\Scripts\python.exe -m research.audit_reversion state/audit_20260928/AAPL_5Min.csv
```

The diagnostic never places orders. Its output lists assumptions and is not a
claim of future profitability.
