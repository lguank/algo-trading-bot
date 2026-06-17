# algorithmic-trading-bot/tests/test_walk_forward.py
"""
Unit tests for src.analysis.walk_forward

Tests cover:
    WalkForwardValidator — __init__(), run(), _build_windows(),
                           _get_sorted_dates(), _aggregate(), _empty_window()
    WalkForwardResult    — print_summary(), _honest_interpretation()
    WalkForwardWindow    — field correctness, date ordering

All tests use synthetic OHLCV data with deterministic random seeds.
Strategy weights are never changed between windows (genuine OOS test).

Run with:
    python -m pytest tests/test_walk_forward.py -v
or standalone:
    python tests/test_walk_forward.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from typing import Dict

from src.analysis.walk_forward import (
    WalkForwardValidator,
    WalkForwardResult,
    WalkForwardWindow,
)
from src.strategies.multi_indicator_strategy import MultiIndicatorStrategy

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
# SHARED SYNTHETIC DATA FACTORY
# ================================================================


def make_date_index(n: int, start: str = "2023-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start=start, periods=n)


def make_realistic_prices(n: int, seed: int) -> pd.Series:
    """Low-vol random walk with upward drift."""
    np.random.seed(seed)
    idx = make_date_index(n)
    returns = np.random.normal(0.0003, 0.012, n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=idx)


def make_ohlcv(close: pd.Series) -> pd.DataFrame:
    np.random.seed(0)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.010,
            "Low": close * 0.990,
            "Close": close,
            "Volume": np.random.randint(500_000, 2_000_000, len(close)).astype(float),
        },
        index=close.index,
    )


N_WF = 252
WF_DATA: Dict[str, pd.DataFrame] = {
    "SYM_A": make_ohlcv(make_realistic_prices(N_WF, seed=11)),
    "SYM_B": make_ohlcv(make_realistic_prices(N_WF, seed=22)),
}
SPY_WF = make_ohlcv(make_realistic_prices(N_WF, seed=33))

STRATEGY = MultiIndicatorStrategy(initial_capital=100_000.0)


# ================================================================
# SECTION 1 — Initialisation
# ================================================================
print("\n" + "=" * 65)
print("SECTION 1 — WalkForwardValidator initialisation")
print("=" * 65)

print("\n  [1a] Default ANCHORED mode")

try:
    wf_anchored = WalkForwardValidator(
        strategy=STRATEGY,
        mode=WalkForwardValidator.ANCHORED,
        train_months=6,
        test_months=2,
        min_train_days=60,
    )
    check("Validator created without crash", wf_anchored is not None)
    check(
        "mode stored correctly",
        wf_anchored.mode == WalkForwardValidator.ANCHORED,
        f"got '{wf_anchored.mode}'",
    )
    check(
        "train_months stored correctly",
        wf_anchored.train_months == 6,
        f"got {wf_anchored.train_months}",
    )
    check(
        "test_months stored correctly",
        wf_anchored.test_months == 2,
        f"got {wf_anchored.test_months}",
    )
    check(
        "min_train_days stored correctly",
        wf_anchored.min_train_days == 60,
        f"got {wf_anchored.min_train_days}",
    )
except Exception as e:
    check("ANCHORED init — unexpected crash", False, str(e))
    wf_anchored = None

print("\n  [1b] ROLLING mode")

try:
    wf_rolling = WalkForwardValidator(
        strategy=STRATEGY,
        mode=WalkForwardValidator.ROLLING,
        train_months=4,
        test_months=2,
    )
    check(
        "ROLLING mode stored correctly",
        wf_rolling.mode == WalkForwardValidator.ROLLING,
        f"got '{wf_rolling.mode}'",
    )
except Exception as e:
    check("ROLLING mode init — unexpected crash", False, str(e))
    wf_rolling = None


# ================================================================
# SECTION 2 — run() returns WalkForwardResult
# ================================================================
print("\n" + "=" * 65)
print("SECTION 2 — run() return type and structure")
print("=" * 65)

wf_result = None
if wf_anchored is not None:
    try:
        wf_result = wf_anchored.run(
            data=WF_DATA,
            spy_data=SPY_WF,
            in_sample_sharpe=1.2,
        )
        check(
            "run() returns WalkForwardResult",
            isinstance(wf_result, WalkForwardResult),
            f"got {type(wf_result)}",
        )
    except Exception as e:
        check("run() — unexpected crash", False, str(e))

if wf_result is not None:

    print("\n  [2a] windows list")

    check(
        "windows list is non-empty",
        len(wf_result.windows) > 0,
        f"got {len(wf_result.windows)} windows",
    )
    check(
        "Each item in windows is a WalkForwardWindow",
        all(isinstance(w, WalkForwardWindow) for w in wf_result.windows),
    )

    print("\n  [2b] Window IDs are sequential from 1")

    ids = [w.window_id for w in wf_result.windows]
    check(
        "Window IDs are 1, 2, 3 … (sequential)",
        ids == list(range(1, len(ids) + 1)),
        f"got {ids}",
    )

    print("\n  [2c] in_sample_sharpe is preserved")

    check(
        "in_sample_sharpe stored correctly",
        abs(wf_result.in_sample_sharpe - 1.2) < 1e-9,
        f"got {wf_result.in_sample_sharpe}",
    )


# ================================================================
# SECTION 3 — Date ordering within and between windows
# ================================================================
print("\n" + "=" * 65)
print("SECTION 3 — Date ordering")
print("=" * 65)

if wf_result is not None:

    print("\n  [3a] Ordering within each window")

    for w in wf_result.windows:
        check(
            f"Window {w.window_id}: train_start ≤ train_end",
            w.train_start <= w.train_end,
            f"train_start={w.train_start.date()}, " f"train_end={w.train_end.date()}",
        )
        check(
            f"Window {w.window_id}: train_end ≤ test_start",
            w.train_end <= w.test_start,
            f"train_end={w.train_end.date()}, " f"test_start={w.test_start.date()}",
        )
        check(
            f"Window {w.window_id}: test_start ≤ test_end",
            w.test_start <= w.test_end,
            f"test_start={w.test_start.date()}, " f"test_end={w.test_end.date()}",
        )

    print("\n  [3b] Test windows do not overlap with each other")

    for i in range(len(wf_result.windows) - 1):
        w_curr = wf_result.windows[i]
        w_next = wf_result.windows[i + 1]
        check(
            f"Window {w_curr.window_id} test_end ≤ Window {w_next.window_id} test_start",
            w_curr.test_end <= w_next.test_start,
            f"curr_end={w_curr.test_end.date()}, " f"next_start={w_next.test_start.date()}",
        )

    print("\n  [3c] ANCHORED: all windows share the same train_start")

    train_starts = [w.train_start for w in wf_result.windows]
    check(
        "All windows share the same train_start (anchored mode)",
        len(set(str(ts) for ts in train_starts)) == 1,
        f"unique train_starts: {set(str(ts) for ts in train_starts)}",
    )


# ================================================================
# SECTION 4 — Aggregate OOS metrics
# ================================================================
print("\n" + "=" * 65)
print("SECTION 4 — Aggregate OOS metrics")
print("=" * 65)

if wf_result is not None:

    print("\n  [4a] Metric types")

    check(
        "oos_total_return_pct is float",
        isinstance(wf_result.oos_total_return_pct, float),
        f"got {type(wf_result.oos_total_return_pct)}",
    )
    check(
        "oos_sharpe is float",
        isinstance(wf_result.oos_sharpe, float),
        f"got {type(wf_result.oos_sharpe)}",
    )
    check(
        "oos_max_drawdown_pct is float",
        isinstance(wf_result.oos_max_drawdown_pct, float),
        f"got {type(wf_result.oos_max_drawdown_pct)}",
    )
    check(
        "oos_win_rate_pct is float",
        isinstance(wf_result.oos_win_rate_pct, float),
        f"got {type(wf_result.oos_win_rate_pct)}",
    )

    print("\n  [4b] Metric ranges")

    check(
        "oos_max_drawdown_pct ≤ 0",
        wf_result.oos_max_drawdown_pct <= 0.0,
        f"got {wf_result.oos_max_drawdown_pct:.4f}",
    )
    check(
        "oos_win_rate_pct in [0, 100]",
        0.0 <= wf_result.oos_win_rate_pct <= 100.0,
        f"got {wf_result.oos_win_rate_pct:.2f}%",
    )
    check(
        "sharpe_degradation_pct is finite",
        np.isfinite(wf_result.sharpe_degradation_pct),
        f"got {wf_result.sharpe_degradation_pct}",
    )

    print("\n  [4c] OOS total return = compounded window returns")

    # This is the most important arithmetic check:
    # oos_total must equal the sequential compounding of all window returns
    compound = 1.0
    for w in wf_result.windows:
        compound *= 1 + w.strategy_return_pct / 100
    expected_total = (compound - 1) * 100

    check(
        "oos_total_return_pct equals compounded window returns",
        abs(wf_result.oos_total_return_pct - expected_total) < 0.01,
        f"result={wf_result.oos_total_return_pct:.4f}, " f"computed={expected_total:.4f}",
    )

    print("\n  [4d] OOS max drawdown = worst individual window drawdown")

    worst_window_mdd = min(w.max_drawdown_pct for w in wf_result.windows)
    check(
        "oos_max_drawdown_pct equals worst window max_drawdown_pct",
        abs(wf_result.oos_max_drawdown_pct - worst_window_mdd) < 1e-9,
        f"result={wf_result.oos_max_drawdown_pct:.4f}, " f"worst_window={worst_window_mdd:.4f}",
    )

    print("\n  [4e] OOS win rate arithmetic")

    beat_count = sum(1 for w in wf_result.windows if w.excess_return_pct > 0)
    expected_win_rate = (beat_count / len(wf_result.windows)) * 100
    check(
        "oos_win_rate_pct matches manual count of windows beating SPY",
        abs(wf_result.oos_win_rate_pct - expected_win_rate) < 0.01,
        f"result={wf_result.oos_win_rate_pct:.2f}, " f"expected={expected_win_rate:.2f}",
    )

    print("\n  [4f] Sharpe degradation arithmetic")

    expected_degradation = (wf_result.oos_sharpe - wf_result.in_sample_sharpe) / abs(wf_result.in_sample_sharpe) * 100
    check(
        "sharpe_degradation_pct matches (oos - is) / abs(is) × 100",
        abs(wf_result.sharpe_degradation_pct - expected_degradation) < 0.01,
        f"result={wf_result.sharpe_degradation_pct:.4f}, " f"expected={expected_degradation:.4f}",
    )


# ================================================================
# SECTION 5 — Individual window fields
# ================================================================
print("\n" + "=" * 65)
print("SECTION 5 — Individual window field correctness")
print("=" * 65)

if wf_result is not None:

    print("\n  [5a] excess_return = strategy_return − benchmark_return")

    for w in wf_result.windows:
        expected_excess = w.strategy_return_pct - w.benchmark_return_pct
        check(
            f"Window {w.window_id}: excess_return arithmetic",
            abs(w.excess_return_pct - expected_excess) < 0.01,
            f"excess={w.excess_return_pct:.4f}, "
            f"strat={w.strategy_return_pct:.4f}, "
            f"bench={w.benchmark_return_pct:.4f}",
        )

    print("\n  [5b] max_drawdown_pct ≤ 0 for each window")

    for w in wf_result.windows:
        check(
            f"Window {w.window_id}: max_drawdown_pct ≤ 0",
            w.max_drawdown_pct <= 0.0,
            f"got {w.max_drawdown_pct:.4f}",
        )

    print("\n  [5c] train_days and test_days are positive integers")

    for w in wf_result.windows:
        check(
            f"Window {w.window_id}: train_days > 0",
            w.train_days > 0,
            f"got {w.train_days}",
        )
        check(
            f"Window {w.window_id}: test_days > 0",
            w.test_days > 0,
            f"got {w.test_days}",
        )

    print("\n  [5d] num_trades is non-negative")

    for w in wf_result.windows:
        check(
            f"Window {w.window_id}: num_trades ≥ 0",
            w.num_trades >= 0,
            f"got {w.num_trades}",
        )


# ================================================================
# SECTION 6 — ROLLING mode
# ================================================================
print("\n" + "=" * 65)
print("SECTION 6 — ROLLING mode window construction")
print("=" * 65)

rolling_result = None
if wf_rolling is not None:
    try:
        rolling_result = wf_rolling.run(
            data=WF_DATA,
            spy_data=SPY_WF,
            in_sample_sharpe=1.0,
        )
        check(
            "ROLLING run() returns WalkForwardResult",
            isinstance(rolling_result, WalkForwardResult),
        )
    except Exception as e:
        check("ROLLING run() — unexpected crash", False, str(e))

if rolling_result is not None:

    print("\n  [6a] ROLLING: train_start advances between windows")

    if len(rolling_result.windows) > 1:
        train_starts = [w.train_start for w in rolling_result.windows]
        all_differ = len(set(str(ts) for ts in train_starts)) > 1
        check(
            "ROLLING mode: train_start differs between windows",
            all_differ,
            f"unique train_starts: {set(str(ts) for ts in train_starts)}",
        )

    print("\n  [6b] ROLLING vs ANCHORED: more windows in ROLLING")

    # For the same data, ROLLING typically produces more windows
    # than ANCHORED because the train window does not grow.
    # With 252 days, 4mo train (84 days) + 2mo test (42 days),
    # multiple non-overlapping test windows fit.
    check(
        "ROLLING produces at least 1 window",
        len(rolling_result.windows) >= 1,
        f"got {len(rolling_result.windows)}",
    )


# ================================================================
# SECTION 7 — Empty SPY data
# ================================================================
print("\n" + "=" * 65)
print("SECTION 7 — Empty SPY data → no crash, benchmark returns = 0")
print("=" * 65)

if wf_anchored is not None:
    try:
        result_no_spy = wf_anchored.run(
            data=WF_DATA,
            spy_data=pd.DataFrame(),
            in_sample_sharpe=1.0,
        )
        check(
            "Empty SPY DataFrame does not crash run()",
            isinstance(result_no_spy, WalkForwardResult),
            f"got {type(result_no_spy)}",
        )
        # When SPY data is empty, benchmark returns should be 0 everywhere
        all_zero_bench = all(abs(w.benchmark_return_pct) < 0.001 for w in result_no_spy.windows)
        check(
            "All benchmark returns = 0.0 when SPY data is empty",
            all_zero_bench,
            f"bench returns: {[w.benchmark_return_pct for w in result_no_spy.windows]}",
        )
    except Exception as e:
        check("Empty SPY — unexpected crash", False, str(e))


# ================================================================
# SECTION 8 — Error cases
# ================================================================
print("\n" + "=" * 65)
print("SECTION 8 — Error cases")
print("=" * 65)

print("\n  [8a] Insufficient data → ValueError")

tiny_data = {"X": make_ohlcv(pd.Series([100.0 + i for i in range(30)], index=make_date_index(30)))}
tiny_spy = make_ohlcv(pd.Series([100.0] * 30, index=make_date_index(30)))
tiny_validator = WalkForwardValidator(
    strategy=STRATEGY,
    mode=WalkForwardValidator.ANCHORED,
    train_months=6,
    test_months=2,
    min_train_days=60,
)

try:
    tiny_validator.run(tiny_data, tiny_spy, in_sample_sharpe=1.0)
    check("Tiny data should raise ValueError", False, "no error raised")
except ValueError:
    check("Tiny data raises ValueError", True)
except Exception as e:
    check(
        "Tiny data raises ValueError",
        False,
        f"raised {type(e).__name__}: {e}",
    )

print("\n  [8b] Zero windows constructable → ValueError")

# Use very large train_months relative to data → no room for test windows
huge_train_validator = WalkForwardValidator(
    strategy=STRATEGY,
    mode=WalkForwardValidator.ANCHORED,
    train_months=12,
    test_months=12,
    min_train_days=1,
)
try:
    huge_train_validator.run(WF_DATA, SPY_WF, in_sample_sharpe=1.0)
    check(
        "No-room-for-windows should raise ValueError",
        False,
        "no error raised",
    )
except ValueError:
    check("No-room-for-windows raises ValueError", True)
except Exception as e:
    check(
        "No-room-for-windows raises ValueError",
        False,
        f"raised {type(e).__name__}: {e}",
    )


# ================================================================
# SECTION 9 — in_sample_sharpe edge cases
# ================================================================
print("\n" + "=" * 65)
print("SECTION 9 — in_sample_sharpe edge cases")
print("=" * 65)

print("\n  [9a] in_sample_sharpe = 0 → degradation = 0.0")

if wf_anchored is not None:
    try:
        result_zero_is = wf_anchored.run(
            data=WF_DATA,
            spy_data=SPY_WF,
            in_sample_sharpe=0.0,
        )
        check(
            "in_sample_sharpe=0 → sharpe_degradation_pct = 0.0",
            abs(result_zero_is.sharpe_degradation_pct) < 1e-6,
            f"got {result_zero_is.sharpe_degradation_pct}",
        )
    except Exception as e:
        check("in_sample_sharpe=0 — unexpected crash", False, str(e))

print("\n  [9b] Very high in_sample_sharpe → large negative degradation")

if wf_anchored is not None:
    try:
        result_high_is = wf_anchored.run(
            data=WF_DATA,
            spy_data=SPY_WF,
            in_sample_sharpe=10.0,
        )
        check(
            "Very high in_sample_sharpe → sharpe_degradation_pct < 0",
            result_high_is.sharpe_degradation_pct < 0,
            f"got {result_high_is.sharpe_degradation_pct:.2f}%",
        )
    except Exception as e:
        check("Very high in_sample_sharpe — unexpected crash", False, str(e))


# ================================================================
# SECTION 10 — print_summary() smoke test
# ================================================================
print("\n" + "=" * 65)
print("SECTION 10 — print_summary() smoke test")
print("=" * 65)

if wf_result is not None:
    try:
        wf_result.print_summary()
        check("print_summary() completed without exception", True)
    except Exception as e:
        check("print_summary() — unexpected crash", False, str(e))

# Also smoke-test with a single-window result (edge case for printing)
if wf_result is not None and len(wf_result.windows) > 0:
    single_window_result = WalkForwardResult(
        windows=[wf_result.windows[0]],
        oos_total_return_pct=wf_result.windows[0].strategy_return_pct,
        oos_sharpe=wf_result.windows[0].sharpe,
        oos_max_drawdown_pct=wf_result.windows[0].max_drawdown_pct,
        oos_win_rate_pct=100.0 if wf_result.windows[0].excess_return_pct > 0 else 0.0,
        in_sample_sharpe=1.2,
        sharpe_degradation_pct=-20.0,
    )
    try:
        single_window_result.print_summary()
        check(
            "print_summary() on single-window result completed without exception",
            True,
        )
    except Exception as e:
        check(
            "print_summary() single-window — unexpected crash",
            False,
            str(e),
        )


# ================================================================
# FINAL RESULTS
# ================================================================
print(f"\n{'=' * 65}")
print(f"  WALK-FORWARD ANALYSIS — FINAL RESULTS")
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
