# algorithmic-trading-bot/tests/test_regime_analysis.py
"""
Unit tests for src.analysis.regime_analysis

Tests cover:
    RegimeClassifier  — classify(), summarise_regimes()
    BenchmarkAnalyser — analyse(), print_comparison(),
                        print_regime_analyser()

All tests use synthetic data with KNOWN mathematical properties
so assertions can be exact or near-exact rather than directional guesses.

Run with:
    python -m pytest tests/test_regime_analysis.py -v
or standalone:
    python tests/test_regime_analysis.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd

from src.analysis.regime_analysis import (
    BenchmarkAnalyser,
    BenchmarkComparison,
    RegimeClassifier,
    RegimeStats,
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
    """
    n business days from start.
    Business days skip weekends — mirrors real market data.
    """
    return pd.bdate_range(start=start, periods=n)


def make_ohlcv(close: pd.Series) -> pd.DataFrame:
    """Wrap a Close series into a minimal OHLCV DataFrame."""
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


def make_bull_prices(n: int = 252, start: float = 100.0) -> pd.Series:
    """
    Pure uptrend — price rises by 0.5 every day.

    Why this shape?
    - After SMA_long (200) bars, SMA_short > SMA_long is guaranteed
    - 20-day return is always positive → BULL classification expected
    - No drawdown: each bar >= all prior bars
    """
    return pd.Series(
        [start + i * 0.5 for i in range(n)],
        index=make_date_index(n),
        dtype=float,
    )


def make_bear_prices(n: int = 252, start: float = 200.0) -> pd.Series:
    """
    Pure downtrend — price falls by 0.5 every day.

    After enough warm-up, SMA_short < SMA_long and 20-day return < 0
    → BEAR classification expected.
    """
    return pd.Series(
        [start - i * 0.5 for i in range(n)],
        index=make_date_index(n),
        dtype=float,
    )


def make_volatile_prices(n: int = 252, seed: int = 42) -> pd.Series:
    """
    High-vol random walk: daily std ≈ 5%.
    Annualised vol ≈ 5% × √252 ≈ 79% >> 25% threshold → VOLATILE.
    """
    np.random.seed(seed)
    idx = make_date_index(n)
    returns = np.random.normal(0, 0.05, n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=idx)


def make_flat_prices(n: int = 252, level: float = 100.0) -> pd.Series:
    """
    Perfectly flat prices.
    Daily return = 0 everywhere → no trend, no volatility → SIDEWAYS.
    """
    return pd.Series([level] * n, index=make_date_index(n), dtype=float)


def make_realistic_prices(n: int = 252, seed: int = 99) -> pd.Series:
    """
    Low-vol random walk with slight upward drift.
    Daily std ≈ 1.2% → annualised ≈ 19% (below 25% threshold).
    """
    np.random.seed(seed)
    idx = make_date_index(n)
    returns = np.random.normal(0.0003, 0.012, n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=idx)


def make_portfolio_nav(prices: pd.Series, initial: float = 100_000.0) -> pd.Series:
    """
    NAV that mirrors price percentage moves.
    NAV_t = initial × (price_t / price_0)
    """
    return initial * (prices / prices.iloc[0])


# ================================================================
# SECTION 1 — RegimeClassifier
# ================================================================
print("\n" + "=" * 65)
print("SECTION 1 — RegimeClassifier")
print("=" * 65)

classifier = RegimeClassifier()

# ── 1a: Return type and length ────────────────────────────────────
print("\n  [1a] Output type and length")

bull_close = make_bull_prices(252)
bull_df = make_ohlcv(bull_close)
regimes = classifier.classify(bull_df)

check(
    "classify() returns pd.Series",
    isinstance(regimes, pd.Series),
    f"got {type(regimes)}",
)
check(
    "Output length equals input length",
    len(regimes) == len(bull_df),
    f"expected {len(bull_df)}, got {len(regimes)}",
)
check(
    "All values are valid regime strings",
    set(regimes.unique()).issubset(
        {RegimeClassifier.BULL, RegimeClassifier.BEAR, RegimeClassifier.VOLATILE, RegimeClassifier.SIDEWAYS}
    ),
    f"unexpected values: {set(regimes.unique())}",
)

# ── 1b: Pure uptrend → BULL dominates in tail ────────────────────
print("\n  [1b] Pure uptrend → BULL regime dominates (final 30 days)")

# First sma_long (200) bars default to SIDEWAYS — insufficient history.
# The LAST 30 bars have full SMA history so BULL should dominate.
last_30 = regimes.iloc[-30:]
bull_count = (last_30 == RegimeClassifier.BULL).sum()

check(
    "Final 30 days: ≥ 20 classified as BULL",
    bull_count >= 20,
    f"BULL days in last 30: {bull_count}",
)

# ── 1c: High-volatility series → VOLATILE dominates ──────────────
print("\n  [1c] High-volatility series → VOLATILE regime dominates")

vol_close = make_volatile_prices(252)
vol_df = make_ohlcv(vol_close)
vol_regimes = classifier.classify(vol_df)
vol_count = (vol_regimes == RegimeClassifier.VOLATILE).sum()

check(
    "High-vol series: ≥ 50 VOLATILE days",
    vol_count >= 50,
    f"VOLATILE days: {vol_count}",
)

# ── 1d: Flat prices → SIDEWAYS only ──────────────────────────────
print("\n  [1d] Flat prices → SIDEWAYS only")

# Zero daily returns → zero volatility → zero 20-day trend return
# → cannot be BULL, BEAR, or VOLATILE
flat_close = make_flat_prices(252)
flat_df = make_ohlcv(flat_close)
flat_regimes = classifier.classify(flat_df)
non_sideways = (flat_regimes != RegimeClassifier.SIDEWAYS).sum()

check(
    "Flat prices → zero BULL / BEAR / VOLATILE days",
    non_sideways == 0,
    f"non-SIDEWAYS days: {non_sideways}",
)

# ── 1e: Short data — classifier warns but does not crash ──────────
print("\n  [1e] Short data (50 bars) — warns but does not crash")

short_df = make_ohlcv(make_bull_prices(50))
try:
    short_regimes = classifier.classify(short_df)
    check(
        "classify() on 50-bar series returns pd.Series",
        isinstance(short_regimes, pd.Series),
    )
    check(
        "Short series length preserved",
        len(short_regimes) == 50,
        f"got {len(short_regimes)}",
    )
except Exception as e:
    check("classify() on 50-bar series — unexpected crash", False, str(e))

# ── 1f: summarise_regimes() ───────────────────────────────────────
print("\n  [1f] summarise_regimes() returns dict with integer counts")

summary = classifier.summarise_regimes(regimes)

check(
    "summarise_regimes() returns dict",
    isinstance(summary, dict),
    f"got {type(summary)}",
)
check(
    "All values in summary are integers",
    all(isinstance(v, (int, np.integer)) for v in summary.values()),
    f"values: {summary}",
)
check(
    "Counts sum to total series length",
    sum(summary.values()) == len(regimes),
    f"sum={sum(summary.values())}, len={len(regimes)}",
)

# ── 1g: VOLATILE priority over BULL ──────────────────────────────
print("\n  [1g] VOLATILE takes priority over BULL in classify()")

# Build a mildly bullish but very noisy series.
# High daily std (5%) should push into VOLATILE even if trend is up.
np.random.seed(5)
n = 252
idx = make_date_index(n)
noisy_uptrend = 100.0 + np.cumsum(np.random.normal(0.5, 5.0, n))  # drift up but huge noise
noisy_df = make_ohlcv(pd.Series(noisy_uptrend, index=idx))
noisy_regimes = classifier.classify(noisy_df)
volatile_days = (noisy_regimes == RegimeClassifier.VOLATILE).sum()

check(
    "Noisy uptrend has VOLATILE days (vol > BULL priority)",
    volatile_days > 0,
    f"VOLATILE days: {volatile_days}",
)

# ── 1h: Custom threshold parameters ──────────────────────────────
print("\n  [1h] Custom vol threshold — tighter threshold → more VOLATILE")

tight_classifier = RegimeClassifier(vol_threshold_annualised=0.05)
tight_regimes = tight_classifier.classify(vol_df)
tight_vol_count = (tight_regimes == RegimeClassifier.VOLATILE).sum()

check(
    "Tighter vol threshold produces more VOLATILE days than default",
    tight_vol_count >= vol_count,
    f"tight={tight_vol_count}, default={vol_count}",
)

# ── 1i: Index is preserved ────────────────────────────────────────
print("\n  [1i] Output index matches input index")

check(
    "classify() output index equals input index",
    regimes.index.equals(bull_df.index),
    f"index mismatch",
)


# ================================================================
# SECTION 2 — BenchmarkAnalyser
# ================================================================
print("\n" + "=" * 65)
print("SECTION 2 — BenchmarkAnalyser")
print("=" * 65)

analyser = BenchmarkAnalyser(risk_free_rate=0.05)

# Build aligned strategy NAV and SPY close series.
# Both share the same date index — alignment is guaranteed.
n_ba = 252
strat_nav = make_portfolio_nav(make_bull_prices(n_ba), initial=100_000.0)
spy_close = make_realistic_prices(n_ba)
spy_close = spy_close * (100.0 / spy_close.iloc[0])  # Normalise to 100

# ── 2a: analyse() returns BenchmarkComparison ────────────────────
print("\n  [2a] analyse() returns BenchmarkComparison")

comparison = None
try:
    comparison = analyser.analyse(strat_nav, spy_close)
    check(
        "analyse() returns BenchmarkComparison",
        isinstance(comparison, BenchmarkComparison),
        f"got {type(comparison)}",
    )
except Exception as e:
    check("analyse() — unexpected crash", False, str(e))

# ── 2b: Return magnitudes and signs ──────────────────────────────
print("\n  [2b] Return magnitudes and signs")

if comparison is not None:
    check(
        "Strategy total return is positive (pure uptrend input)",
        comparison.strategy_total_return_pct > 0,
        f"got {comparison.strategy_total_return_pct:.2f}%",
    )
    check(
        "excess_return = strategy_return − benchmark_return",
        abs(
            comparison.excess_return_pct
            - (comparison.strategy_total_return_pct - comparison.benchmark_total_return_pct)
        )
        < 0.01,
        f"excess={comparison.excess_return_pct:.4f}",
    )

# ── 2c: Beta ─────────────────────────────────────────────────────
print("\n  [2c] Beta")

if comparison is not None:
    check(
        "Beta is a float",
        isinstance(comparison.beta, float),
        f"got {type(comparison.beta)}",
    )
    check(
        "Beta is finite (no NaN or Inf)",
        np.isfinite(comparison.beta),
        f"got {comparison.beta}",
    )

# ── 2d: Identical series → beta ≈ 1, excess return ≈ 0 ──────────
print("\n  [2d] Identical strategy and benchmark → beta ≈ 1, excess ≈ 0")

# When strategy NAV = SPY NAV (normalised to same scale),
# beta should be 1.0 and excess return should be 0.
spy_as_nav = make_portfolio_nav(spy_close, initial=100_000.0)

try:
    identical_comparison = analyser.analyse(spy_as_nav, spy_close)
    check(
        "Identical series: beta ≈ 1.0",
        abs(identical_comparison.beta - 1.0) < 0.05,
        f"got {identical_comparison.beta:.4f}",
    )
    check(
        "Identical series: excess return ≈ 0.0%",
        abs(identical_comparison.excess_return_pct) < 0.01,
        f"got {identical_comparison.excess_return_pct:.4f}%",
    )
    check(
        "Identical series: correlation = 1.0",
        abs(identical_comparison.correlation_with_benchmark - 1.0) < 1e-6,
        f"got {identical_comparison.correlation_with_benchmark:.6f}",
    )
except Exception as e:
    check("Identical series analyse() — unexpected crash", False, str(e))

# ── 2e: Information ratio is finite ──────────────────────────────
print("\n  [2e] Information ratio")

if comparison is not None:
    check(
        "information_ratio is a float",
        isinstance(comparison.information_ratio, float),
        f"got {type(comparison.information_ratio)}",
    )
    check(
        "information_ratio is finite",
        np.isfinite(comparison.information_ratio),
        f"got {comparison.information_ratio}",
    )

# ── 2f: Correlation is bounded ────────────────────────────────────
print("\n  [2f] Correlation with benchmark")

if comparison is not None:
    check(
        "Correlation is between -1 and +1",
        -1.0 <= comparison.correlation_with_benchmark <= 1.0,
        f"got {comparison.correlation_with_benchmark:.4f}",
    )

# ── 2g: Max drawdown signs ────────────────────────────────────────
print("\n  [2g] Max drawdown values")

if comparison is not None:
    check(
        "Strategy max drawdown ≤ 0 (pure uptrend → zero drawdown)",
        comparison.strategy_max_dd <= 0.01,
        f"got {comparison.strategy_max_dd:.4f}%",
    )
    check(
        "Benchmark max drawdown ≤ 0",
        comparison.benchmark_max_dd <= 0.01,
        f"got {comparison.benchmark_max_dd:.4f}%",
    )

# ── 2h: Rolling series types ─────────────────────────────────────
print("\n  [2h] Rolling metric series are pd.Series")

if comparison is not None:
    check(
        "rolling_sharpe_30d is pd.Series",
        isinstance(comparison.rolling_sharpe_30d, pd.Series),
    )
    check(
        "rolling_sharpe_90d is pd.Series",
        isinstance(comparison.rolling_sharpe_90d, pd.Series),
    )
    check(
        "rolling_alpha_30d is pd.Series",
        isinstance(comparison.rolling_alpha_30d, pd.Series),
    )
    check(
        "rolling_sharpe_30d length equals input length minus 1",
        len(comparison.rolling_sharpe_30d) == len(strat_nav) - 1,
        f"got {len(comparison.rolling_sharpe_30d)}",
    )

# ── 2i: Regime stats list ─────────────────────────────────────────
print("\n  [2i] Regime stats")

if comparison is not None:
    check(
        "regime_stats is a list",
        isinstance(comparison.regime_stats, list),
        f"got {type(comparison.regime_stats)}",
    )
    valid_names = {
        RegimeClassifier.BULL,
        RegimeClassifier.BEAR,
        RegimeClassifier.VOLATILE,
        RegimeClassifier.SIDEWAYS,
    }
    for rs in comparison.regime_stats:
        check(
            f"RegimeStats '{rs.regime_name}' is a valid regime string",
            rs.regime_name in valid_names,
            f"got '{rs.regime_name}'",
        )
        check(
            f"RegimeStats '{rs.regime_name}' has duration_days > 0",
            rs.duration_days > 0,
            f"duration={rs.duration_days}",
        )

# ── 2j: No overlapping dates → ValueError ────────────────────────
print("\n  [2j] Misaligned dates (no overlap) → ValueError")

future_idx = make_date_index(50, start="2030-01-01")
strat_future = pd.Series([100_000.0] * 50, index=future_idx)
past_idx = make_date_index(50, start="2020-01-01")
spy_past = pd.Series([100.0] * 50, index=past_idx)

try:
    analyser.analyse(strat_future, spy_past)
    check("No-overlap should raise ValueError", False, "no error raised")
except ValueError:
    check("No-overlap raises ValueError", True)
except Exception as e:
    check(
        "No-overlap raises ValueError",
        False,
        f"raised {type(e).__name__}: {e}",
    )

# ── 2k: print_comparison() smoke test ────────────────────────────
print("\n  [2k] print_comparison() smoke test")

if comparison is not None:
    try:
        comparison.print_comparison()
        check("print_comparison() completed without exception", True)
    except Exception as e:
        check("print_comparison() — unexpected crash", False, str(e))

# ── 2l: print_regime_analyser() smoke test ───────────────────────
print("\n  [2l] print_regime_analyser() smoke test")

if comparison is not None:
    try:
        analyser.print_regime_analyser(comparison)
        check("print_regime_analyser() completed without exception", True)
    except Exception as e:
        check("print_regime_analyser() — unexpected crash", False, str(e))

# ── 2m: Shorter strategy that underperforms SPY ───────────────────
print("\n  [2m] Underperforming strategy → negative excess return")

bear_nav = make_portfolio_nav(make_bear_prices(n_ba), initial=100_000.0)

try:
    under_comparison = analyser.analyse(bear_nav, spy_close)
    check(
        "Underperforming strategy has negative excess return",
        under_comparison.excess_return_pct < 0,
        f"got {under_comparison.excess_return_pct:.2f}%",
    )
    check(
        "Underperforming strategy total return < benchmark",
        under_comparison.strategy_total_return_pct < under_comparison.benchmark_total_return_pct,
        f"strat={under_comparison.strategy_total_return_pct:.2f}%, "
        f"bench={under_comparison.benchmark_total_return_pct:.2f}%",
    )
except Exception as e:
    check("Underperforming strategy analyse() — unexpected crash", False, str(e))


# ================================================================
# FINAL RESULTS
# ================================================================
print(f"\n{'=' * 65}")
print(f"  REGIME ANALYSIS — FINAL RESULTS")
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
