# causal-audit-checks

Lightweight, deterministic Python diagnostics for auditing historical market data and backtest execution assumptions before capital is exposed.

Built for **Crypto Perps** and **Python / MetaTrader 5** pipelines. Zero strategy logic—strictly data integrity and causal execution checks.

---

## Checks Included (`audit_checks.py`)

1. **UTC Bar Continuity (`audit_utc_continuity`)**
   Detects dropped candles, exchange maintenance windows, duplicate or out-of-order timestamps, and non-uniform intervals that silently break bar-count schedulers.
2. **Multi-Timeframe Causal Alignment (`audit_mtf_lookahead`)**
   Flags rows where a higher-timeframe bar's actual close timestamp exceeds the lower-timeframe decision timestamp—catching silent `resample` / `merge_asof` look-ahead leakage.
3. **Variable Spread & Rollover Regime (`audit_spread_regime`)**
   Compares static/flat backtest spread assumptions against empirical bid/ask quantiles (`p50`, `p95`, `p99`, `max`), inverted quotes, and UTC rollover window expansion.

---

## Quick Run

```bash
pip install numpy pandas
python audit_checks.py
