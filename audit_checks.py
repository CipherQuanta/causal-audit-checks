"""Deterministic execution and data-integrity diagnostics for quantitative backtests.

Zero strategy or alpha logic. Built to detect silent causal leaks and
microstructure modeling flaws prior to live capital deployment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ContinuityReport:
    """Summary of UTC timestamp continuity and bar-spacing checks."""

    total_rows: int
    duplicate_timestamps: int
    non_monotonic_events: int
    gap_events: int
    irregular_interval_events: int
    estimated_missing_bars: int
    max_gap_seconds: float

    @property
    def passed(self) -> bool:
        return (
            self.duplicate_timestamps == 0
            and self.non_monotonic_events == 0
            and self.gap_events == 0
            and self.irregular_interval_events == 0
        )


@dataclass(frozen=True)
class LookaheadReport:
    """Summary of multi-timeframe causal alignment checks."""

    total_decisions: int
    violation_count: int
    violation_ratio: float
    max_leak_seconds: float

    @property
    def passed(self) -> bool:
        return self.violation_count == 0


@dataclass(frozen=True)
class SpreadAuditReport:
    """Summary of empirical bid/ask spread behavior versus flat backtest assumptions."""

    total_quotes: int
    inverted_quotes: int
    assumed_flat_spread: float
    pct_above_assumed: float
    p50_spread: float
    p95_spread: float
    p99_spread: float
    max_spread: float
    regular_p95_spread: float
    rollover_p95_spread: float
    rollover_expansion_ratio: float

    @property
    def passed(self) -> bool:
        return self.inverted_quotes == 0 and self.pct_above_assumed <= 5.0


def audit_utc_continuity(
    timestamps: pd.Series,
    expected_freq_seconds: int,
) -> ContinuityReport:
    """Audit UTC bar timestamps for gaps, duplicates, and phase-shifting irregularities."""
    if expected_freq_seconds <= 0:
        raise ValueError("expected_freq_seconds must be positive.")

    ts = pd.to_datetime(timestamps, utc=True)
    if len(ts) < 2:
        raise ValueError("At least two timestamps are required.")

    duplicates = int(ts.duplicated().sum())
    diffs = ts.diff().dropna().dt.total_seconds()

    # Flag out-of-order rows before inspecting forward spacing.
    non_monotonic = int((diffs < 0).sum())
    positive_diffs = diffs[diffs > 0]

    # Identify missing-bar gaps and intervals that are not clean multiples of base frequency.
    gaps = positive_diffs[positive_diffs > expected_freq_seconds]
    remainder = np.mod(positive_diffs.to_numpy(dtype=float), float(expected_freq_seconds))
    irregular = int(
        np.sum((remainder > 1e-6) & (np.abs(remainder - expected_freq_seconds) > 1e-6))
    )

    est_missing = (
        int(
            np.maximum(
                0, np.floor(gaps.to_numpy(dtype=float) / expected_freq_seconds) - 1
            ).sum()
        )
        if not gaps.empty
        else 0
    )
    max_gap = float(gaps.max()) if not gaps.empty else 0.0

    return ContinuityReport(
        total_rows=len(ts),
        duplicate_timestamps=duplicates,
        non_monotonic_events=non_monotonic,
        gap_events=int(len(gaps)),
        irregular_interval_events=irregular,
        estimated_missing_bars=est_missing,
        max_gap_seconds=round(max_gap, 3),
    )


def audit_mtf_lookahead(
    ltf_decision_ts: pd.Series,
    htf_bar_close_ts: pd.Series,
) -> LookaheadReport:
    """Verify higher-timeframe bars are strictly closed at or before each LTF decision."""
    if len(ltf_decision_ts) != len(htf_bar_close_ts):
        raise ValueError("Input series must have identical lengths.")
    if len(ltf_decision_ts) == 0:
        raise ValueError("Input series cannot be empty.")

    ltf = pd.to_datetime(ltf_decision_ts, utc=True)
    htf_close = pd.to_datetime(htf_bar_close_ts, utc=True)

    # Positive delta means the decision consumed an HTF bar that had not yet closed.
    leak_seconds = (htf_close - ltf).dt.total_seconds()
    violations = leak_seconds[leak_seconds > 0]

    count = int(len(violations))
    total = len(ltf)
    return LookaheadReport(
        total_decisions=total,
        violation_count=count,
        violation_ratio=round(count / total, 6),
        max_leak_seconds=round(float(violations.max()), 3) if count > 0 else 0.0,
    )


def audit_spread_regime(
    bid: pd.Series,
    ask: pd.Series,
    timestamps: pd.Series,
    assumed_flat_spread: float,
    rollover_utc_hours: tuple[int, ...] = (21, 22),
) -> SpreadAuditReport:
    """Compare static backtest spread assumptions against empirical bid/ask behavior."""
    if not (len(bid) == len(ask) == len(timestamps)):
        raise ValueError("bid, ask, and timestamps must have identical lengths.")
    if len(bid) == 0:
        raise ValueError("Input series cannot be empty.")

    ts = pd.to_datetime(timestamps, utc=True).reset_index(drop=True)
    spread = (ask.astype(float) - bid.astype(float)).reset_index(drop=True)

    # Separate corrupted/crossed quotes (ask < bid) before computing quantiles.
    inverted = int((spread < 0).sum())
    valid_mask = spread >= 0
    valid_spread = spread[valid_mask]

    if valid_spread.empty:
        raise ValueError("No valid non-negative spreads found.")

    ts_valid = ts[valid_mask]
    rollover_mask = ts_valid.dt.hour.isin(rollover_utc_hours)

    regular_spreads = valid_spread[~rollover_mask]
    rollover_spreads = valid_spread[rollover_mask]

    reg_p95 = float(regular_spreads.quantile(0.95)) if not regular_spreads.empty else 0.0
    roll_p95 = float(rollover_spreads.quantile(0.95)) if not rollover_spreads.empty else 0.0
    ratio = round(roll_p95 / reg_p95, 2) if reg_p95 > 0 else 0.0

    return SpreadAuditReport(
        total_quotes=len(spread),
        inverted_quotes=inverted,
        assumed_flat_spread=float(assumed_flat_spread),
        pct_above_assumed=round(float((valid_spread > assumed_flat_spread).mean() * 100.0), 2),
        p50_spread=round(float(valid_spread.quantile(0.50)), 6),
        p95_spread=round(float(valid_spread.quantile(0.95)), 6),
        p99_spread=round(float(valid_spread.quantile(0.99)), 6),
        max_spread=round(float(valid_spread.max()), 6),
        regular_p95_spread=round(reg_p95, 6),
        rollover_p95_spread=round(roll_p95, 6),
        rollover_expansion_ratio=ratio,
    )


def _run_synthetic_demo() -> None:
    """Self-contained demonstration exposing all three failure modes."""
    # 1. Continuity check: inject a 4-minute maintenance gap into 1m UTC bars.
    base_bars = pd.date_range("2026-11-01 00:00:00", periods=10, freq="1min", tz="UTC")
    gapped_bars = pd.Series(list(base_bars[:5]) + list(base_bars[9:]))
    continuity = audit_utc_continuity(gapped_bars, expected_freq_seconds=60)

    # 2. MTF look-ahead check: mix unclosed H1 references with a post-close decision.
    ltf_ts = pd.Series([
        pd.Timestamp("2026-11-01 00:15:00", tz="UTC"),
        pd.Timestamp("2026-11-01 00:45:00", tz="UTC"),
        pd.Timestamp("2026-11-01 01:00:00", tz="UTC"),
        pd.Timestamp("2026-11-01 01:15:00", tz="UTC"),
    ])
    htf_close_ts = pd.Series([pd.Timestamp("2026-11-01 01:00:00", tz="UTC")] * 4)
    lookahead = audit_mtf_lookahead(ltf_ts, htf_close_ts)

    # 3. Spread regime check: simulate spread widening during 21:00-22:00 UTC rollover.
    quote_ts = pd.Series(pd.date_range("2026-11-01 18:00:00", periods=360, freq="1min", tz="UTC"))
    rng = np.random.default_rng(42)
    is_rollover = quote_ts.dt.hour.isin((21, 22))
    raw_spread = np.where(
        is_rollover,
        rng.uniform(0.60, 1.40, len(quote_ts)),
        rng.uniform(0.10, 0.25, len(quote_ts)),
    )
    bid = pd.Series(2650.0 + rng.normal(0.0, 0.5, len(quote_ts)))
    ask = bid + raw_spread
    spread_report = audit_spread_regime(bid, ask, quote_ts, assumed_flat_spread=0.20)

    print("1. UTC Continuity:", asdict(continuity), "| PASS:", continuity.passed)
    print("2. MTF Look-Ahead:", asdict(lookahead), "| PASS:", lookahead.passed)
    print("3. Spread Regime: ", asdict(spread_report), "| PASS:", spread_report.passed)


if __name__ == "__main__":
    _run_synthetic_demo()
