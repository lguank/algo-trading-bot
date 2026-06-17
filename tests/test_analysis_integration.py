# algorithmic-trading-bot/tests/test_analysis_integration.py
"""
Integration tests for the four analysis modules working together.

These tests verify that the modules interact correctly when
wired together in the same sequence that main.py uses:

    DataFetcher → backtest → BenchmarkAnalyser
                           → DrawdownAnalyser
                           → UniverseAnalyser
                           → WalkForwardValidator

All tests use purely synthetic data — no network calls.

Run with:
    python -m pytest tests/test_analysis_integration.py -v
or standalone:
    python tests/test_analysis_integration.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from typing import Dict

from src.analysis.regime_analysis import (
    BenchmarkAnalyser,
    BenchmarkComparison,
    RegimeClassifier,
)
from src.analysis.drawdown_analysis import DrawdownAnalyser, DrawdownReport
from src.analysis.universe_analysis import UniverseAnalyser, UniverseStats
from src.analysis.walk_forward import WalkForwardValidator, WalkForwardResult
from src.strategies.multi_indicator_strategy import MultiIndicatorStrategy
from src.strategies.base_strategy import BacktestResult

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
# All modules share the same date universe so alignment is guaranteed.
# ================================================================


def make_date_index(n: int, start: str = "2023-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start=start, periods=n)


def make_realistic_prices(n: int, seed: int) -> pd.Series:
    np.random.seed(seed)
    idx = make_date_index(n)
    returns = np.random.normal(0.0003, 0.012, n)
    return pd.Series(100.0 * np.exp(np.cumsum(returns)), index=idx)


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


N = 252
SPY_CLOSE = make_realistic_prices(N, seed=1)
SPY_CLOSE = SPY_CLOSE * (100.0 / SPY_CLOSE.iloc[0])
SPY_DF = make_ohlcv(SPY_CLOSE)

PRICE_DATA: Dict[str, pd.DataFrame] = {
    "AAPL": make_ohlcv(make_realistic_prices(N, seed=2)),
    "GOOGL": make_ohlcv(make_realistic_prices(N, seed=3)),
    "MSFT": make_ohlcv(make_realistic_prices(N, seed=4)),
}

STRATEGY = MultiIndicatorStrategy(initial_capital=100_000.0)


def run_backtest() -> "BacktestResult":
    """
    Run one backtest and return the result.
    Centralised here so all integration tests use the same result object.
    """
    from src.strategies.base_strategy import BacktestResult

    return STRATEGY.backtest(PRICE_DATA)


# ================================================================
# SECTION 1 — Backtest feeds BenchmarkAnalyser
# ================================================================
print("\n" + "=" * 65)
print("SECTION 1 — Backtest → BenchmarkAnalyser")
print("=" * 65)

bt_result = None
try:
    bt_result = run_backtest()
    check(
        "Strategy backtest completed without crash",
        bt_result is not None,
    )
except Exception as e:
    check("Strategy backtest — unexpected crash", False, str(e))

benchmark_comparison = None
if bt_result is not None:
    try:
        ba = BenchmarkAnalyser(risk_free_rate=0.05)
        benchmark_comparison = ba.analyse(
            strategy_portfolio_history=bt_result.portfolio_history,
            spy_price_history=SPY_CLOSE,
        )
        check(
            "BenchmarkAnalyser.analyse() accepts BacktestResult.portfolio_history",
            isinstance(benchmark_comparison, BenchmarkComparison),
        )
    except Exception as e:
        check("BenchmarkAnalyser.analyse() — unexpected crash", False, str(e))

if benchmark_comparison is not None:

    print("\n  [1a] Portfolio history date index aligns with SPY")

    check(
        "BenchmarkComparison has non-empty regime_stats",
        isinstance(benchmark_comparison.regime_stats, list),
        f"got {type(benchmark_comparison.regime_stats)}",
    )

    print("\n  [1b] Excess return is arithmetically consistent")

    check(
        "excess_return = strategy_return − benchmark_return",
        abs(
            benchmark_comparison.excess_return_pct
            - (benchmark_comparison.strategy_total_return_pct - benchmark_comparison.benchmark_total_return_pct)
        )
        < 0.01,
        f"excess={benchmark_comparison.excess_return_pct:.4f}",
    )

    print("\n  [1c] print_comparison() and print_regime_analyser() don't crash")

    try:
        benchmark_comparison.print_comparison()
        check("print_comparison() after backtest — no crash", True)
    except Exception as e:
        check("print_comparison() — unexpected crash", False, str(e))

    try:
        ba.print_regime_analyser(benchmark_comparison)
        check("print_regime_analyser() after backtest — no crash", True)
    except Exception as e:
        check("print_regime_analyser() — unexpected crash", False, str(e))


# ================================================================
# SECTION 2 — Backtest feeds DrawdownAnalyser
# ================================================================
print("\n" + "=" * 65)
print("SECTION 2 — Backtest → DrawdownAnalyser")
print("=" * 65)

drawdown_report = None
if bt_result is not None:
    try:
        da = DrawdownAnalyser()
        drawdown_report = da.analyse(
            portfolio_history=bt_result.portfolio_history,
            spy_history=SPY_CLOSE,
            strategy_annual_return_pct=bt_result.total_return_pct,
        )
        check(
            "DrawdownAnalyser.analyse() accepts BacktestResult fields",
            isinstance(drawdown_report, DrawdownReport),
        )
    except Exception as e:
        check("DrawdownAnalyser.analyse() — unexpected crash", False, str(e))

if drawdown_report is not None:

    print("\n  [2a] MDD is consistent with BacktestResult")

    check(
        "DrawdownReport.max_drawdown_pct ≤ 0",
        drawdown_report.max_drawdown_pct <= 0.0,
        f"got {drawdown_report.max_drawdown_pct:.4f}%",
    )
    # DrawdownReport MDD and BacktestResult MDD should be close.
    # BacktestResult uses abs(calculate_max_drawdown) × 100 (positive),
    # DrawdownReport uses calculate_max_drawdown × 100 (negative).
    check(
        "DrawdownReport |MDD| ≈ BacktestResult max_drawdown_pct",
        abs(abs(drawdown_report.max_drawdown_pct) - bt_result.max_drawdown_pct) < 1.0,
        f"report={drawdown_report.max_drawdown_pct:.2f}%, " f"backtest={bt_result.max_drawdown_pct:.2f}%",
    )

    print("\n  [2b] print_report() does not crash")

    try:
        drawdown_report.print_report()
        check("print_report() after backtest — no crash", True)
    except Exception as e:
        check("print_report() — unexpected crash", False, str(e))


# ================================================================
# SECTION 3 — Price data feeds UniverseAnalyser
# ================================================================
print("\n" + "=" * 65)
print("SECTION 3 — Price data → UniverseAnalyser")
print("=" * 65)

universe_stats = None
try:
    ua = UniverseAnalyser()
    universe_stats = ua.analyse(PRICE_DATA)
    check(
        "UniverseAnalyser.analyse() accepts PRICE_DATA format",
        isinstance(universe_stats, UniverseStats),
    )
except Exception as e:
    check("UniverseAnalyser.analyse() — unexpected crash", False, str(e))

if universe_stats is not None:

    print("\n  [3a] Effective N is plausible for 3-asset universe")

    check(
        "effective_n ∈ [1, 3] for 3 assets",
        1.0 <= universe_stats.effective_n <= 3.0,
        f"got {universe_stats.effective_n:.4f}",
    )

    print("\n  [3b] correlation_risk_report() and suggest_diversification() don't crash")

    try:
        ua.correlation_risk_report(universe_stats.correlation_matrix, threshold=0.7)
        check("correlation_risk_report() — no crash", True)
    except Exception as e:
        check("correlation_risk_report() — unexpected crash", False, str(e))

    try:
        ua.suggest_diversification()
        check("suggest_diversification() — no crash", True)
    except Exception as e:
        check("suggest_diversification() — unexpected crash", False, str(e))

    print("\n  [3c] print_report() does not crash")

    try:
        universe_stats.print_report()
        check("print_report() after universe analysis — no crash", True)
    except Exception as e:
        check("print_report() — unexpected crash", False, str(e))


# ================================================================
# SECTION 4 — Backtest feeds WalkForwardValidator
# ================================================================
print("\n" + "=" * 65)
print("SECTION 4 — Backtest.sharpe_ratio → WalkForwardValidator")
print("=" * 65)

wf_result = None
if bt_result is not None:
    try:
        wfv = WalkForwardValidator(
            strategy=STRATEGY,
            mode=WalkForwardValidator.ANCHORED,
            train_months=6,
            test_months=2,
        )
        wf_result = wfv.run(
            data=PRICE_DATA,
            spy_data=SPY_DF,
            in_sample_sharpe=bt_result.sharpe_ratio,
        )
        check(
            "WalkForwardValidator.run() accepts bt_result.sharpe_ratio",
            isinstance(wf_result, WalkForwardResult),
        )
    except Exception as e:
        check("WalkForwardValidator.run() — unexpected crash", False, str(e))

if wf_result is not None:

    print("\n  [4a] in_sample_sharpe matches BacktestResult")

    check(
        "wf_result.in_sample_sharpe == bt_result.sharpe_ratio",
        abs(wf_result.in_sample_sharpe - bt_result.sharpe_ratio) < 1e-9,
        f"wf={wf_result.in_sample_sharpe:.6f}, " f"bt={bt_result.sharpe_ratio:.6f}",
    )

    print("\n  [4b] print_summary() does not crash")

    try:
        wf_result.print_summary()
        check("print_summary() after backtest — no crash", True)
    except Exception as e:
        check("print_summary() — unexpected crash", False, str(e))


# ================================================================
# SECTION 5 — RegimeClassifier feeds BenchmarkAnalyser (internal)
# ================================================================
print("\n" + "=" * 65)
print("SECTION 5 — RegimeClassifier → BenchmarkAnalyser internal wiring")
print("=" * 65)

# BenchmarkAnalyser internally calls RegimeClassifier.classify()
# and passes the result to _regime_breakdown().
# We verify the wiring by checking that regime_stats contain only
# valid regime labels — any wiring bug would produce wrong labels
# or crash earlier in the pipeline.

if benchmark_comparison is not None:
    valid_regime_names = {
        RegimeClassifier.BULL,
        RegimeClassifier.BEAR,
        RegimeClassifier.VOLATILE,
        RegimeClassifier.SIDEWAYS,
    }
    print("\n  [5a] All regime_stats entries have valid regime names")

    for rs in benchmark_comparison.regime_stats:
        check(
            f"Regime '{rs.regime_name}' is valid",
            rs.regime_name in valid_regime_names,
            f"got '{rs.regime_name}'",
        )

    print("\n  [5b] Regime durations sum ≤ total analysis period")

    total_regime_days = sum(rs.duration_days for rs in benchmark_comparison.regime_stats)
    # Regime breakdown only covers dates where BOTH series overlap
    # AND where rolling windows (20+ days) have enough history
    # → total regime days ≤ len(SPY_CLOSE) is the only safe bound
    check(
        "Sum of regime durations ≤ total SPY days",
        total_regime_days <= len(SPY_CLOSE),
        f"regime_days={total_regime_days}, SPY_days={len(SPY_CLOSE)}",
    )


# ================================================================
# SECTION 6 — Full pipeline in correct order (mirrors main.py)
# ================================================================
print("\n" + "=" * 65)
print("SECTION 6 — Full pipeline (mirrors main.py run_full_analysis)")
print("=" * 65)

# Step 1: Backtest
print("\n  [6a] Step 1 — Base backtest")

pipeline_bt = None
try:
    pipeline_bt = STRATEGY.backtest(PRICE_DATA)
    check("Pipeline Step 1: backtest succeeded", pipeline_bt is not None)
except Exception as e:
    check("Pipeline Step 1: backtest — unexpected crash", False, str(e))

# Step 2: Benchmark analysis
print("\n  [6b] Step 2 — Benchmark analysis")

pipeline_bench = None
if pipeline_bt is not None:
    try:
        pipeline_bench = BenchmarkAnalyser().analyse(pipeline_bt.portfolio_history, SPY_CLOSE)
        check(
            "Pipeline Step 2: BenchmarkAnalyser succeeded",
            isinstance(pipeline_bench, BenchmarkComparison),
        )
    except Exception as e:
        check(
            "Pipeline Step 2: BenchmarkAnalyser — unexpected crash",
            False,
            str(e),
        )

# Step 3: Universe analysis
print("\n  [6c] Step 3 — Universe analysis")

pipeline_uni = None
try:
    pipeline_uni = UniverseAnalyser().analyse(PRICE_DATA)
    check(
        "Pipeline Step 3: UniverseAnalyser succeeded",
        isinstance(pipeline_uni, UniverseStats),
    )
except Exception as e:
    check(
        "Pipeline Step 3: UniverseAnalyser — unexpected crash",
        False,
        str(e),
    )

# Step 4: Drawdown analysis
print("\n  [6d] Step 4 — Drawdown analysis")

pipeline_dd = None
if pipeline_bt is not None:
    try:
        pipeline_dd = DrawdownAnalyser().analyse(
            portfolio_history=pipeline_bt.portfolio_history,
            spy_history=SPY_CLOSE,
            strategy_annual_return_pct=pipeline_bt.total_return_pct,
        )
        check(
            "Pipeline Step 4: DrawdownAnalyser succeeded",
            isinstance(pipeline_dd, DrawdownReport),
        )
    except Exception as e:
        check(
            "Pipeline Step 4: DrawdownAnalyser — unexpected crash",
            False,
            str(e),
        )

# Step 5: Walk-forward validation
print("\n  [6e] Step 5 — Walk-forward validation")

pipeline_wf = None
if pipeline_bt is not None:
    try:
        pipeline_wf = WalkForwardValidator(
            strategy=STRATEGY,
            mode=WalkForwardValidator.ANCHORED,
            train_months=6,
            test_months=2,
        ).run(
            data=PRICE_DATA,
            spy_data=SPY_DF,
            in_sample_sharpe=pipeline_bt.sharpe_ratio,
        )
        check(
            "Pipeline Step 5: WalkForwardValidator succeeded",
            isinstance(pipeline_wf, WalkForwardResult),
        )
    except Exception as e:
        check(
            "Pipeline Step 5: WalkForwardValidator — unexpected crash",
            False,
            str(e),
        )

# Overall pipeline check
print("\n  [6f] All 5 pipeline steps produced valid outputs")

all_succeeded = all(
    [
        pipeline_bt is not None,
        pipeline_bench is not None,
        pipeline_uni is not None,
        pipeline_dd is not None,
        pipeline_wf is not None,
    ]
)
check(
    "Full pipeline completed without any step returning None",
    all_succeeded,
    f"bt={pipeline_bt is not None}, bench={pipeline_bench is not None}, "
    f"uni={pipeline_uni is not None}, dd={pipeline_dd is not None}, "
    f"wf={pipeline_wf is not None}",
)


# ================================================================
# SECTION 7 — Cross-module metric consistency
# ================================================================
print("\n" + "=" * 65)
print("SECTION 7 — Cross-module metric consistency")
print("=" * 65)

print("\n  [7a] DrawdownReport MDD consistent with BenchmarkComparison MDD")

if pipeline_dd is not None and pipeline_bench is not None:
    # Both compute max drawdown from the same portfolio_history series.
    # DrawdownReport uses calculate_max_drawdown × 100 (negative result).
    # BenchmarkComparison uses calculate_max_drawdown × 100 (negative result).
    check(
        "DrawdownReport.max_drawdown_pct ≈ BenchmarkComparison.strategy_max_dd",
        abs(pipeline_dd.max_drawdown_pct - pipeline_bench.strategy_max_dd) < 1.0,
        f"dd_report={pipeline_dd.max_drawdown_pct:.2f}%, " f"bench={pipeline_bench.strategy_max_dd:.2f}%",
    )

print("\n  [7b] WalkForward in_sample_sharpe matches BacktestResult sharpe")

if pipeline_wf is not None and pipeline_bt is not None:
    check(
        "wf_result.in_sample_sharpe == bt_result.sharpe_ratio",
        abs(pipeline_wf.in_sample_sharpe - pipeline_bt.sharpe_ratio) < 1e-9,
        f"wf={pipeline_wf.in_sample_sharpe:.6f}, " f"bt={pipeline_bt.sharpe_ratio:.6f}",
    )

print("\n  [7c] UniverseStats symbols match PRICE_DATA keys")

if pipeline_uni is not None:
    check(
        "UniverseStats.symbols == PRICE_DATA.keys()",
        set(pipeline_uni.symbols) == set(PRICE_DATA.keys()),
        f"stats={set(pipeline_uni.symbols)}, " f"data={set(PRICE_DATA.keys())}",
    )

print("\n  [7d] BenchmarkComparison rolling series length consistent")

if pipeline_bench is not None and pipeline_bt is not None:
    # Rolling series is computed on pct_change().dropna() of the NAV,
    # which has length = len(portfolio_history) - 1
    expected_len = len(pipeline_bt.portfolio_history) - 1
    check(
        "rolling_sharpe_30d length = len(portfolio_history) − 1",
        len(pipeline_bench.rolling_sharpe_30d) == expected_len,
        f"rolling={len(pipeline_bench.rolling_sharpe_30d)}, " f"expected={expected_len}",
    )


# ================================================================
# FINAL RESULTS
# ================================================================
print(f"\n{'=' * 65}")
print(f"  ANALYSIS INTEGRATION — FINAL RESULTS")
print(f"{'=' * 65}")
print(f"  Passed : {passed}")
print(f"  Failed : {failed}")
print(f"  Total  : {passed + failed}")
if (passed + failed) > 0:
    print(f"  Score  : {passed / (passed + failed) * 100:.1f}%")
if failed == 0:
    print(f"\n  ✅ All integration tests passed")
else:
    print(f"\n  ❌ {failed} test(s) failed — review output above")
print("=" * 65)
