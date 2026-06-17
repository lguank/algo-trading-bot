# algorithmic-trading-bot/tests/test_drawdown_analysis.py
"""
Unit tests for src.analysis.drawdown_analysis

Tests cover:
    DrawdownAnalyser — analyse(), _identify_periods(), _build_period()
    DrawdownReport   — print_report(), _honest_interpretation()
    DrawdownPeriod   — field correctness, is_recovered flag

All tests use synthetic NAV series with mathematically known properties
so assertions are exact or near-exact rather than directional.

Run with:
    python -m pytest tests/test_drawdown_analysis.py -v
or standalone:
    python tests/test_drawdown_analysis.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd

from src.analysis.drawdown_analysis import (
    DrawdownAnalyser,
    DrawdownPeriod,
    DrawdownReport,
)

# ── test tracking ─────────────────────────────────────────────────
passed = 0
failed = 0


def check(test_name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        print(f"    ✅ {test_name}")
        passed += 1
    else:
        print(f"    ❌ {test_name}  {detail}")
        failed += 1


# ================================================================
# SHARED SYNTHETIC DATA
# ================================================================


def make_date_index(n: int, start: str = "2023-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start=start, periods=n)


def make_portfolio_nav(prices: pd.Series, initial: float = 100_000.0) -> pd.Series:
    return initial * (prices / prices.iloc[0])


dd_analyser = DrawdownAnalyser()


# ================================================================
# SECTION 1 — Known exact drawdown arithmetic
# ================================================================
print("\n" + "=" * 65)
print("SECTION 1 — Known exact drawdown arithmetic")
print("=" * 65)

# ── 1a: Classic peak → trough → recovery ─────────────────────────
print("\n  [1a] NAV: 100 → 120 (peak) → 90 (trough) → 130 (recovery)")

# Expected MDD = (90 − 120) / 120 = −0.25 = −25.00%
known_nav = pd.Series(
    [100, 105, 110, 120, 115, 100, 90, 95, 110, 130],
    index=make_date_index(10),
    dtype=float,
)
flat_spy = pd.Series([100.0] * 10, index=known_nav.index)

known_report = None
try:
    known_report = dd_analyser.analyse(known_nav, flat_spy, strategy_annual_return_pct=30.0)
    check(
        "analyse() returns DrawdownReport",
        isinstance(known_report, DrawdownReport),
        f"got {type(known_report)}",
    )
except Exception as e:
    check("analyse() on known series — unexpected crash", False, str(e))

if known_report is not None:
    check(
        "MDD ≈ −25% (peak=120, trough=90)",
        abs(known_report.max_drawdown_pct - (-25.0)) < 0.5,
        f"got {known_report.max_drawdown_pct:.2f}%",
    )
    check(
        "MDD is negative (represents a loss)",
        known_report.max_drawdown_pct < 0,
        f"got {known_report.max_drawdown_pct:.2f}%",
    )

# ── 1b: Deeper drawdown gives lower (more negative) MDD ──────────
print("\n  [1b] Deeper trough → more negative MDD")

# Expected MDD = (50 − 100) / 100 = −0.50 = −50%
deep_nav = pd.Series(
    [100, 95, 80, 60, 50, 70, 90, 110, 120, 130, 140],
    index=make_date_index(11),
    dtype=float,
)
deep_spy = pd.Series([100.0] * 11, index=deep_nav.index)

try:
    deep_report = dd_analyser.analyse(deep_nav, deep_spy, strategy_annual_return_pct=10.0)
    check(
        "Deeper trough: MDD ≈ −50%",
        abs(deep_report.max_drawdown_pct - (-50.0)) < 1.0,
        f"got {deep_report.max_drawdown_pct:.2f}%",
    )
    check(
        "Deeper drawdown more negative than known series",
        deep_report.max_drawdown_pct < known_report.max_drawdown_pct,
        f"deep={deep_report.max_drawdown_pct:.2f}%, " f"known={known_report.max_drawdown_pct:.2f}%",
    )
except Exception as e:
    check("Deeper trough analyse() — unexpected crash", False, str(e))


# ================================================================
# SECTION 2 — Pure uptrend (zero drawdown)
# ================================================================
print("\n" + "=" * 65)
print("SECTION 2 — Pure uptrend → zero drawdown")
print("=" * 65)

up_nav = pd.Series(
    [100 + i for i in range(100)],
    index=make_date_index(100),
    dtype=float,
)
flat_spy_100 = pd.Series([100.0] * 100, index=up_nav.index)

up_report = None
try:
    up_report = dd_analyser.analyse(up_nav, flat_spy_100, strategy_annual_return_pct=50.0)
except Exception as e:
    check("Pure uptrend analyse() — unexpected crash", False, str(e))

if up_report is not None:
    check(
        "MDD = 0.0 for pure uptrend",
        abs(up_report.max_drawdown_pct) < 0.001,
        f"got {up_report.max_drawdown_pct:.6f}%",
    )
    check(
        "% time underwater = 0 for pure uptrend",
        up_report.pct_time_underwater < 0.1,
        f"got {up_report.pct_time_underwater:.4f}%",
    )
    check(
        "No drawdown periods identified",
        len(up_report.top_n_drawdowns) == 0,
        f"got {len(up_report.top_n_drawdowns)} periods",
    )


# ================================================================
# SECTION 3 — Calmar ratio
# ================================================================
print("\n" + "=" * 65)
print("SECTION 3 — Calmar ratio")
print("=" * 65)

# Calmar = annual_return_pct / abs(max_drawdown_pct)
# With annual return = 30% and MDD ≈ −25%: Calmar ≈ 30/25 = 1.20

print("\n  [3a] Calmar ratio arithmetic")

if known_report is not None:
    expected_calmar = 30.0 / abs(known_report.max_drawdown_pct)
    check(
        "Calmar ratio ≈ annual_return / abs(MDD)",
        abs(known_report.calmar_ratio - expected_calmar) < 0.05,
        f"expected {expected_calmar:.4f}, got {known_report.calmar_ratio:.4f}",
    )
    check(
        "Calmar ratio is positive when annual return > 0",
        known_report.calmar_ratio > 0,
        f"got {known_report.calmar_ratio:.4f}",
    )

print("\n  [3b] Calmar ratio with negative annual return")

negative_nav = pd.Series(
    [100, 95, 90, 85, 80, 75, 70, 65, 60, 55],
    index=make_date_index(10),
    dtype=float,
)
neg_spy = pd.Series([100.0] * 10, index=negative_nav.index)

try:
    neg_report = dd_analyser.analyse(negative_nav, neg_spy, strategy_annual_return_pct=-30.0)
    check(
        "Calmar ratio is negative when annual return < 0",
        neg_report.calmar_ratio < 0,
        f"got {neg_report.calmar_ratio:.4f}",
    )
except Exception as e:
    check("Negative return analyse() — unexpected crash", False, str(e))


# ================================================================
# SECTION 4 — Ulcer index
# ================================================================
print("\n" + "=" * 65)
print("SECTION 4 — Ulcer index")
print("=" * 65)

print("\n  [4a] Ulcer index is always non-negative")

if known_report is not None:
    check(
        "Ulcer index ≥ 0",
        known_report.ulcer_index >= 0,
        f"got {known_report.ulcer_index:.6f}",
    )

print("\n  [4b] Pure uptrend has ulcer index = 0")

if up_report is not None:
    check(
        "Ulcer index = 0 for pure uptrend",
        abs(up_report.ulcer_index) < 1e-9,
        f"got {up_report.ulcer_index:.10f}",
    )

print("\n  [4c] Higher volatility nav → higher ulcer index than smooth nav")

smooth_nav = pd.Series(
    [100, 105, 110, 105, 110, 115, 110, 115, 120, 125],
    index=make_date_index(10),
    dtype=float,
)
choppy_nav = pd.Series(
    [100, 120, 80, 130, 70, 140, 60, 150, 50, 160],
    index=make_date_index(10),
    dtype=float,
)
spy_10 = pd.Series([100.0] * 10, index=smooth_nav.index)

try:
    smooth_report = dd_analyser.analyse(smooth_nav, spy_10, 10.0)
    choppy_report = dd_analyser.analyse(choppy_nav, spy_10, 10.0)
    check(
        "Choppy NAV has higher ulcer index than smooth NAV",
        choppy_report.ulcer_index > smooth_report.ulcer_index,
        f"choppy={choppy_report.ulcer_index:.4f}, " f"smooth={smooth_report.ulcer_index:.4f}",
    )
except Exception as e:
    check("Ulcer index comparison — unexpected crash", False, str(e))


# ================================================================
# SECTION 5 — Recovery tracking
# ================================================================
print("\n" + "=" * 65)
print("SECTION 5 — Recovery tracking")
print("=" * 65)

# nav goes: up → down → FULL recovery → up again
# Exactly 1 completed drawdown period expected
recovery_nav = pd.Series(
    [100, 110, 120, 100, 80, 100, 120, 140, 160, 180],
    index=make_date_index(10),
    dtype=float,
)
recovery_spy = pd.Series([100.0] * 10, index=recovery_nav.index)

rec_report = None
try:
    rec_report = dd_analyser.analyse(recovery_nav, recovery_spy, strategy_annual_return_pct=20.0)
except Exception as e:
    check("Recovery tracking analyse() — unexpected crash", False, str(e))

print("\n  [5a] Recovered periods")

if rec_report is not None:
    recovered = [p for p in rec_report.top_n_drawdowns if p.is_recovered]
    check(
        "At least one recovered drawdown period identified",
        len(recovered) >= 1,
        f"recovered: {len(recovered)}",
    )
    for p in recovered:
        check(
            f"Recovered period rank={p.rank}: recovery_date is not None",
            p.recovery_date is not None,
            f"got {p.recovery_date}",
        )
        check(
            f"Recovered period rank={p.rank}: days_to_recovery is not None",
            p.days_to_recovery is not None,
            f"got {p.days_to_recovery}",
        )
        check(
            f"Recovered period rank={p.rank}: days_to_trough ≥ 1",
            p.days_to_trough >= 1,
            f"got {p.days_to_trough}",
        )

print("\n  [5b] Unrecovered periods at end of series")

# Series ends below its own peak → final drawdown is never recovered
unrecovered_nav = pd.Series(
    [100, 110, 120, 115, 100, 90, 85, 88, 86, 84],
    index=make_date_index(10),
    dtype=float,
)
unrec_spy = pd.Series([100.0] * 10, index=unrecovered_nav.index)

try:
    unrec_report = dd_analyser.analyse(unrecovered_nav, unrec_spy, strategy_annual_return_pct=-20.0)
    unrecovered = [p for p in unrec_report.top_n_drawdowns if not p.is_recovered]
    check(
        "At least one unrecovered drawdown period identified",
        len(unrecovered) >= 1,
        f"unrecovered: {len(unrecovered)}",
    )
    for p in unrecovered:
        check(
            f"Unrecovered period rank={p.rank}: recovery_date is None",
            p.recovery_date is None,
            f"got {p.recovery_date}",
        )
        check(
            f"Unrecovered period rank={p.rank}: days_to_recovery is None",
            p.days_to_recovery is None,
            f"got {p.days_to_recovery}",
        )
except Exception as e:
    check("Unrecovered drawdown — unexpected crash", False, str(e))


# ================================================================
# SECTION 6 — Time underwater
# ================================================================
print("\n" + "=" * 65)
print("SECTION 6 — Percentage time underwater")
print("=" * 65)

print("\n  [6a] Time underwater is between 0% and 100%")

if known_report is not None:
    check(
        "pct_time_underwater in [0, 100]",
        0.0 <= known_report.pct_time_underwater <= 100.0,
        f"got {known_report.pct_time_underwater:.2f}%",
    )

print("\n  [6b] Pure downtrend → high time underwater")

# Every bar after the first is below the starting peak.
down_nav = pd.Series(
    [100 - i for i in range(50)],
    index=make_date_index(50),
    dtype=float,
)
down_spy = pd.Series([100.0] * 50, index=down_nav.index)

try:
    down_report = dd_analyser.analyse(down_nav, down_spy, strategy_annual_return_pct=-80.0)
    check(
        "Pure downtrend: pct_time_underwater > 80%",
        down_report.pct_time_underwater > 80.0,
        f"got {down_report.pct_time_underwater:.2f}%",
    )
except Exception as e:
    check("Pure downtrend analyse() — unexpected crash", False, str(e))


# ================================================================
# SECTION 7 — Concurrent SPY attribution
# ================================================================
print("\n" + "=" * 65)
print("SECTION 7 — Concurrent SPY attribution")
print("=" * 65)

print("\n  [7a] concurrent_spy_drawdown_pct is a float for each period")

if known_report is not None:
    for p in known_report.top_n_drawdowns:
        check(
            f"Period rank={p.rank}: concurrent_spy_drawdown_pct is float",
            isinstance(p.concurrent_spy_drawdown_pct, float),
            f"got {type(p.concurrent_spy_drawdown_pct)}",
        )

print("\n  [7b] Narrative attribution string is non-empty")

if known_report is not None:
    for p in known_report.top_n_drawdowns:
        check(
            f"Period rank={p.rank}: likely_cause is non-empty string",
            isinstance(p.likely_cause, str) and len(p.likely_cause) > 10,
            f"got: '{p.likely_cause[:30]}'",
        )

print("\n  [7c] Benchmark comparison note is a non-empty string")

if known_report is not None:
    check(
        "benchmark_comparison_note is a non-empty string",
        isinstance(known_report.benchmark_comparison_note, str) and len(known_report.benchmark_comparison_note) > 10,
        f"got: '{known_report.benchmark_comparison_note[:40]}'",
    )

print("\n  [7d] SPY dropping concurrently → attribution note reflects it")

# Build a drawdown period where SPY also drops significantly
drop_nav = pd.Series(
    [100, 110, 90, 70, 80, 100, 120, 125, 130, 135, 140],
    index=make_date_index(11),
    dtype=float,
)
drop_spy = pd.Series(
    [100, 108, 85, 65, 75, 95, 115, 120, 125, 130, 135],  # SPY also drops
    index=drop_nav.index,
    dtype=float,
)

try:
    drop_report = dd_analyser.analyse(drop_nav, drop_spy, strategy_annual_return_pct=5.0)
    for p in drop_report.top_n_drawdowns:
        if p.concurrent_spy_drawdown_pct < -5:
            check(
                "Systematic cause identified when SPY drops > 5%",
                "Systematic" in p.likely_cause or "market" in p.likely_cause.lower(),
                f"cause: '{p.likely_cause[:60]}'",
            )
except Exception as e:
    check("SPY attribution — unexpected crash", False, str(e))


# ================================================================
# SECTION 8 — DrawdownPeriod field ordering (rank assignment)
# ================================================================
print("\n" + "=" * 65)
print("SECTION 8 — DrawdownPeriod rank ordering")
print("=" * 65)

print("\n  [8a] Periods are sorted worst-first (most negative rank=1)")

if known_report is not None and len(known_report.top_n_drawdowns) > 1:
    for i in range(len(known_report.top_n_drawdowns) - 1):
        p_curr = known_report.top_n_drawdowns[i]
        p_next = known_report.top_n_drawdowns[i + 1]
        check(
            f"Period rank={p_curr.rank} drawdown ≤ period rank={p_next.rank}",
            p_curr.drawdown_pct <= p_next.drawdown_pct,
            f"rank{p_curr.rank}={p_curr.drawdown_pct:.2f}, " f"rank{p_next.rank}={p_next.drawdown_pct:.2f}",
        )

print("\n  [8b] Ranks are sequential starting from 1")

if known_report is not None:
    ranks = [p.rank for p in known_report.top_n_drawdowns]
    check(
        "Ranks are 1, 2, 3 … (sequential)",
        ranks == list(range(1, len(ranks) + 1)),
        f"got {ranks}",
    )


# ================================================================
# SECTION 9 — Edge cases
# ================================================================
print("\n" + "=" * 65)
print("SECTION 9 — Edge cases")
print("=" * 65)

print("\n  [9a] Insufficient data (< 10 points) → ValueError")

tiny_nav = pd.Series([100.0, 99.0, 98.0], index=make_date_index(3))
tiny_spy = pd.Series([100.0, 99.0, 98.0], index=tiny_nav.index)

try:
    dd_analyser.analyse(tiny_nav, tiny_spy, strategy_annual_return_pct=0.0)
    check("Tiny series should raise ValueError", False, "no error raised")
except ValueError:
    check("Tiny series raises ValueError", True)
except Exception as e:
    check(
        "Tiny series raises ValueError",
        False,
        f"raised {type(e).__name__}: {e}",
    )

print("\n  [9b] Single large drawdown is captured in top_n")

single_dd_nav = pd.Series(
    [100, 50, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118],
    index=make_date_index(12),
    dtype=float,
)
single_spy = pd.Series([100.0] * 12, index=single_dd_nav.index)

try:
    single_report = dd_analyser.analyse(single_dd_nav, single_spy, strategy_annual_return_pct=20.0)
    check(
        "Single large drawdown is in top_n_drawdowns",
        len(single_report.top_n_drawdowns) >= 1,
        f"got {len(single_report.top_n_drawdowns)}",
    )
    check(
        "Single drawdown ≈ −50%",
        abs(single_report.max_drawdown_pct - (-50.0)) < 1.0,
        f"got {single_report.max_drawdown_pct:.2f}%",
    )
except Exception as e:
    check("Single drawdown — unexpected crash", False, str(e))

print("\n  [9c] top_n parameter limits periods returned")

try:
    limited_report = dd_analyser.analyse(known_nav, flat_spy, strategy_annual_return_pct=30.0, top_n=1)
    check(
        "top_n=1 returns at most 1 period",
        len(limited_report.top_n_drawdowns) <= 1,
        f"got {len(limited_report.top_n_drawdowns)}",
    )
except Exception as e:
    check("top_n parameter — unexpected crash", False, str(e))


# ================================================================
# SECTION 10 — print_report() smoke test
# ================================================================
print("\n" + "=" * 65)
print("SECTION 10 — print_report() smoke test")
print("=" * 65)

if known_report is not None:
    try:
        known_report.print_report()
        check("print_report() completed without exception", True)
    except Exception as e:
        check("print_report() — unexpected crash", False, str(e))

# Smoke test on unrecovered report too
try:
    unrec_report.print_report()
    check(
        "print_report() on unrecovered drawdown completed without exception",
        True,
    )
except Exception as e:
    check(
        "print_report() on unrecovered drawdown — unexpected crash",
        False,
        str(e),
    )


# ================================================================
# FINAL RESULTS
# ================================================================
print(f"\n{'=' * 65}")
print(f"  DRAWDOWN ANALYSIS — FINAL RESULTS")
print(f"{'=' * 65}")
print(f"  Passed : {passed}")
print(f"  Failed : {failed}")
print(f"  Total  : {passed + failed}")
if (passed + failed) > 0:
    print(f"  Score  : {passed / (passed + failed) * 100:.1f}%")
if failed == 0:
    print(f"\n  ✅ All tests passed")
else:
    print(f"\n  ❌ {failed} test(s) failed — review output above")
print("=" * 65)
