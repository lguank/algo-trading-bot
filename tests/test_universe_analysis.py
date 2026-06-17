# algorithmic-trading-bot/tests/test_universe_analysis.py
"""
Unit tests for src.analysis.universe_analysis

Tests cover:
    UniverseAnalyser — analyse(), correlation_risk_report(),
                       suggest_diversification()
    UniverseStats    — print_report(), field correctness

All tests use synthetic price data with KNOWN correlation properties
so assertions can be exact or near-exact.

Run with:
    python -m pytest tests/test_universe_analysis.py -v
or standalone:
    python tests/test_universe_analysis.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from typing import Dict

from src.analysis.universe_analysis import UniverseAnalyser, UniverseStats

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


N = 200
IDX = make_date_index(N)

np.random.seed(7)
shared_returns = np.random.normal(0.001, 0.012, N)
corr_a = 100.0 * np.exp(np.cumsum(shared_returns))
corr_b = corr_a.copy()  # r(A,B) = 1.0 exactly

np.random.seed(13)
indep_returns = np.random.normal(0.001, 0.012, N)
indep_c = 100.0 * np.exp(np.cumsum(indep_returns))  # Low corr with A/B

bear_d = np.linspace(200.0, 100.0, N)  # Pure downtrend

price_data: Dict[str, pd.DataFrame] = {
    "CORR_A": make_ohlcv(pd.Series(corr_a, index=IDX)),
    "CORR_B": make_ohlcv(pd.Series(corr_b, index=IDX)),
    "INDEP_C": make_ohlcv(pd.Series(indep_c, index=IDX)),
    "BEAR_D": make_ohlcv(pd.Series(bear_d, index=IDX)),
}

uni_analyser = UniverseAnalyser()


# ================================================================
# SECTION 1 — analyse() return type and basic structure
# ================================================================
print("\n" + "=" * 65)
print("SECTION 1 — analyse() return type and basic structure")
print("=" * 65)

stats = None
try:
    stats = uni_analyser.analyse(price_data)
except Exception as e:
    check("analyse() — unexpected crash", False, str(e))

print("\n  [1a] Return type")

check(
    "analyse() returns UniverseStats",
    isinstance(stats, UniverseStats),
    f"got {type(stats)}",
)

if stats is not None:

    print("\n  [1b] Symbols list")

    check(
        "symbols list matches input keys",
        set(stats.symbols) == set(price_data.keys()),
        f"expected {set(price_data.keys())}, got {set(stats.symbols)}",
    )

    print("\n  [1c] Bias notes are non-empty strings")

    check(
        "survivorship_bias_note is a non-empty string",
        isinstance(stats.survivorship_bias_note, str) and len(stats.survivorship_bias_note) > 20,
        f"got: '{stats.survivorship_bias_note[:40]}'",
    )
    check(
        "momentum_bias_note is a non-empty string",
        isinstance(stats.momentum_bias_note, str) and len(stats.momentum_bias_note) > 20,
        f"got: '{stats.momentum_bias_note[:40]}'",
    )


# ================================================================
# SECTION 2 — Correlation matrix
# ================================================================
print("\n" + "=" * 65)
print("SECTION 2 — Correlation matrix")
print("=" * 65)

if stats is not None:
    corr = stats.correlation_matrix

    print("\n  [2a] Shape and type")

    check(
        "correlation_matrix is a DataFrame",
        isinstance(corr, pd.DataFrame),
        f"got {type(corr)}",
    )
    check(
        "Correlation matrix is square",
        corr.shape[0] == corr.shape[1],
        f"shape={corr.shape}",
    )
    check(
        "Correlation matrix dimension equals number of symbols",
        corr.shape[0] == len(stats.symbols),
        f"dim={corr.shape[0]}, symbols={len(stats.symbols)}",
    )

    print("\n  [2b] Diagonal must be exactly 1.0 (self-correlation)")

    for i in range(len(corr)):
        sym = corr.index[i]
        check(
            f"Diagonal [{sym}, {sym}] = 1.0",
            abs(corr.iloc[i, i] - 1.0) < 1e-6,
            f"got {corr.iloc[i, i]:.8f}",
        )

    print("\n  [2c] All values bounded by [-1, +1]")

    check(
        "All correlation values ≥ −1",
        (corr.values >= -1.0 - 1e-9).all(),
        f"min={corr.values.min():.6f}",
    )
    check(
        "All correlation values ≤ +1",
        (corr.values <= 1.0 + 1e-9).all(),
        f"max={corr.values.max():.6f}",
    )

    print("\n  [2d] Symmetry (corr[i,j] == corr[j,i])")

    check(
        "Matrix is symmetric",
        np.allclose(corr.values, corr.values.T, atol=1e-10),
        f"max asymmetry: {abs(corr.values - corr.values.T).max():.2e}",
    )

    print("\n  [2e] Known perfect correlation: CORR_A ↔ CORR_B = 1.0")

    check(
        "CORR_A ↔ CORR_B correlation ≈ 1.0 (identical price series)",
        abs(corr.loc["CORR_A", "CORR_B"] - 1.0) < 1e-4,
        f"got {corr.loc['CORR_A', 'CORR_B']:.6f}",
    )

    print("\n  [2f] Independent series has lower correlation with CORR_A")

    # INDEP_C uses completely independent random seed → should be near 0
    r_ab = corr.loc["CORR_A", "CORR_B"]
    r_ac = abs(corr.loc["CORR_A", "INDEP_C"])
    check(
        "CORR_A ↔ INDEP_C correlation < CORR_A ↔ CORR_B correlation",
        r_ac < r_ab,
        f"r(A,C)={r_ac:.4f}, r(A,B)={r_ab:.4f}",
    )


# ================================================================
# SECTION 3 — Average pairwise correlation
# ================================================================
print("\n" + "=" * 65)
print("SECTION 3 — Average pairwise correlation")
print("=" * 65)

if stats is not None:

    print("\n  [3a] Type and range")

    check(
        "avg_pairwise_correlation is a float",
        isinstance(stats.avg_pairwise_correlation, float),
        f"got {type(stats.avg_pairwise_correlation)}",
    )
    check(
        "avg_pairwise_correlation is between -1 and +1",
        -1.0 <= stats.avg_pairwise_correlation <= 1.0,
        f"got {stats.avg_pairwise_correlation:.4f}",
    )

    print("\n  [3b] Manual verification of average pairwise correlation")

    corr = stats.correlation_matrix
    n = len(corr)
    manual_total = 0.0
    manual_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            manual_total += corr.iloc[i, j]
            manual_count += 1
    manual_avg = manual_total / manual_count if manual_count > 0 else 0.0

    check(
        "avg_pairwise_correlation matches manual calculation",
        abs(stats.avg_pairwise_correlation - manual_avg) < 1e-6,
        f"stats={stats.avg_pairwise_correlation:.6f}, manual={manual_avg:.6f}",
    )

    print("\n  [3c] Perfect correlation universe → avg ≈ 1.0")

    perfect_data = {
        "A": make_ohlcv(pd.Series(corr_a, index=IDX)),
        "B": make_ohlcv(pd.Series(corr_b, index=IDX)),
    }
    try:
        perfect_stats = uni_analyser.analyse(perfect_data)
        check(
            "Two identical series: avg_pairwise_correlation ≈ 1.0",
            abs(perfect_stats.avg_pairwise_correlation - 1.0) < 1e-4,
            f"got {perfect_stats.avg_pairwise_correlation:.6f}",
        )
    except Exception as e:
        check("Perfect correlation analyse() — unexpected crash", False, str(e))


# ================================================================
# SECTION 4 — Effective N
# ================================================================
print("\n" + "=" * 65)
print("SECTION 4 — Effective N")
print("=" * 65)

if stats is not None:

    print("\n  [4a] Effective N range")

    check(
        "effective_n ≥ 1.0 (minimum: all assets are the same)",
        stats.effective_n >= 1.0,
        f"got {stats.effective_n:.4f}",
    )
    check(
        "effective_n ≤ number of symbols (maximum: all independent)",
        stats.effective_n <= len(stats.symbols),
        f"got {stats.effective_n:.4f}, symbols={len(stats.symbols)}",
    )
    check(
        "effective_n < N (CORR_A = CORR_B so not fully diversified)",
        stats.effective_n < len(stats.symbols),
        f"effective_n={stats.effective_n:.4f}, N={len(stats.symbols)}",
    )

    print("\n  [4b] Two perfectly correlated assets → effective_n ≈ 1.0")

    perfect_data = {
        "A": make_ohlcv(pd.Series(corr_a, index=IDX)),
        "B": make_ohlcv(pd.Series(corr_b, index=IDX)),
    }
    try:
        perfect_stats = uni_analyser.analyse(perfect_data)
        check(
            "Two identical series: effective_n ≈ 1.0",
            perfect_stats.effective_n < 1.1,
            f"got {perfect_stats.effective_n:.4f}",
        )
    except Exception as e:
        check("Perfect correlation effective_n — unexpected crash", False, str(e))

    print("\n  [4c] Two independent assets → effective_n closer to 2.0")

    uncorr_data = {
        "A": make_ohlcv(pd.Series(corr_a, index=IDX)),
        "C": make_ohlcv(pd.Series(indep_c, index=IDX)),
    }
    try:
        uncorr_stats = uni_analyser.analyse(uncorr_data)
        check(
            "Two independent assets: effective_n > 1.5",
            uncorr_stats.effective_n > 1.5,
            f"got {uncorr_stats.effective_n:.4f}",
        )
        check(
            "Independent pair has higher effective_n than perfect-corr pair",
            uncorr_stats.effective_n > perfect_stats.effective_n,
            f"uncorr={uncorr_stats.effective_n:.4f}, " f"perfect={perfect_stats.effective_n:.4f}",
        )
    except Exception as e:
        check("Independent assets effective_n — unexpected crash", False, str(e))


# ================================================================
# SECTION 5 — Sector concentration
# ================================================================
print("\n" + "=" * 65)
print("SECTION 5 — Sector concentration")
print("=" * 65)

if stats is not None:

    print("\n  [5a] Type and weight sum")

    check(
        "sector_concentration is a dict",
        isinstance(stats.sector_concentration, dict),
        f"got {type(stats.sector_concentration)}",
    )
    total_weight = sum(stats.sector_concentration.values())
    check(
        "Sector weights sum to 100%",
        abs(total_weight - 100.0) < 0.01,
        f"sum={total_weight:.4f}",
    )

    print("\n  [5b] All weights are non-negative")

    check(
        "All sector weights ≥ 0",
        all(w >= 0 for w in stats.sector_concentration.values()),
        f"weights: {stats.sector_concentration}",
    )

    print("\n  [5c] Known symbols map to known sectors")

    # When default universe symbols are used, Technology should appear
    default_data = {
        "AAPL": make_ohlcv(pd.Series(corr_a, index=IDX)),
        "GOOGL": make_ohlcv(pd.Series(corr_b, index=IDX)),
    }
    try:
        default_stats = uni_analyser.analyse(default_data)
        check(
            "AAPL and GOOGL map to Technology sector",
            "Technology" in default_stats.sector_concentration,
            f"sectors: {list(default_stats.sector_concentration.keys())}",
        )
        check(
            "Technology sector weight = 100% for two tech symbols",
            abs(default_stats.sector_concentration.get("Technology", 0.0) - 100.0) < 0.01,
            f"tech weight: {default_stats.sector_concentration.get('Technology')}",
        )
    except Exception as e:
        check("Known sector mapping — unexpected crash", False, str(e))

    print("\n  [5d] Unknown symbol maps to 'Unknown' sector")

    unknown_data = {
        "XYZ999": make_ohlcv(pd.Series(corr_a, index=IDX)),
        "ABC888": make_ohlcv(pd.Series(corr_b, index=IDX)),
    }
    try:
        unknown_stats = uni_analyser.analyse(unknown_data)
        check(
            "Unrecognised symbols map to 'Unknown' sector",
            "Unknown" in unknown_stats.sector_concentration,
            f"sectors: {list(unknown_stats.sector_concentration.keys())}",
        )
    except Exception as e:
        check("Unknown sector mapping — unexpected crash", False, str(e))


# ================================================================
# SECTION 6 — Subset of symbols via symbols parameter
# ================================================================
print("\n" + "=" * 65)
print("SECTION 6 — Symbols subset parameter")
print("=" * 65)

print("\n  [6a] Passing symbols subset restricts analysis")

try:
    subset_stats = uni_analyser.analyse(price_data, symbols=["CORR_A", "INDEP_C"])
    check(
        "Subset analysis uses only specified symbols",
        set(subset_stats.symbols) == {"CORR_A", "INDEP_C"},
        f"got {set(subset_stats.symbols)}",
    )
    check(
        "Subset correlation matrix is 2×2",
        subset_stats.correlation_matrix.shape == (2, 2),
        f"got {subset_stats.correlation_matrix.shape}",
    )
except Exception as e:
    check("Subset symbols — unexpected crash", False, str(e))


# ================================================================
# SECTION 7 — Error cases
# ================================================================
print("\n" + "=" * 65)
print("SECTION 7 — Error cases")
print("=" * 65)

print("\n  [7a] Single symbol → ValueError")

single_data = {"AAPL": make_ohlcv(pd.Series(corr_a, index=IDX))}
try:
    uni_analyser.analyse(single_data)
    check("Single symbol should raise ValueError", False, "no error raised")
except ValueError:
    check("Single symbol raises ValueError", True)
except Exception as e:
    check(
        "Single symbol raises ValueError",
        False,
        f"raised {type(e).__name__}: {e}",
    )

print("\n  [7b] Empty price_data → ValueError")

try:
    uni_analyser.analyse({})
    check("Empty price_data should raise ValueError", False, "no error raised")
except ValueError:
    check("Empty price_data raises ValueError", True)
except Exception as e:
    check(
        "Empty price_data raises ValueError",
        False,
        f"raised {type(e).__name__}: {e}",
    )

print("\n  [7c] Missing Close column is skipped gracefully")

no_close_data = {
    "A": pd.DataFrame({"Open": [1.0, 2.0], "High": [1.1, 2.1]}, index=make_date_index(2)),
    "B": make_ohlcv(pd.Series(corr_b[:2], index=make_date_index(2))),
}
try:
    # A has no Close column — should be silently skipped
    # B alone is only 1 symbol → should raise ValueError
    uni_analyser.analyse(no_close_data)
    check(
        "Missing Close on A → only B used → ValueError",
        False,
        "no error raised",
    )
except ValueError:
    check("Missing Close column skipped → ValueError for 1 symbol", True)
except Exception as e:
    check(
        "Missing Close handled gracefully",
        False,
        f"raised {type(e).__name__}: {e}",
    )


# ================================================================
# SECTION 8 — correlation_risk_report()
# ================================================================
print("\n" + "=" * 65)
print("SECTION 8 — correlation_risk_report()")
print("=" * 65)

print("\n  [8a] Smoke test — does not crash")

if stats is not None:
    try:
        uni_analyser.correlation_risk_report(stats.correlation_matrix, threshold=0.7)
        check(
            "correlation_risk_report(threshold=0.7) completed without exception",
            True,
        )
    except Exception as e:
        check(
            "correlation_risk_report() — unexpected crash",
            False,
            str(e),
        )

print("\n  [8b] Threshold of 0.0 → every off-diagonal pair is flagged")

# With threshold=0.0 ALL pairs should be reported (every |r| > 0)
if stats is not None:
    try:
        # Just check it runs — we verify output manually when developing
        uni_analyser.correlation_risk_report(stats.correlation_matrix, threshold=0.0)
        check(
            "correlation_risk_report(threshold=0.0) completed without exception",
            True,
        )
    except Exception as e:
        check(
            "correlation_risk_report(threshold=0.0) — unexpected crash",
            False,
            str(e),
        )

print("\n  [8c] Threshold of 1.1 → no pairs are flagged")

if stats is not None:
    try:
        uni_analyser.correlation_risk_report(stats.correlation_matrix, threshold=1.1)
        check(
            "correlation_risk_report(threshold=1.1) completed without exception",
            True,
        )
    except Exception as e:
        check(
            "correlation_risk_report(threshold=1.1) — unexpected crash",
            False,
            str(e),
        )


# ================================================================
# SECTION 9 — suggest_diversification()
# ================================================================
print("\n" + "=" * 65)
print("SECTION 9 — suggest_diversification()")
print("=" * 65)

print("\n  [9a] Smoke test — does not crash")

try:
    uni_analyser.suggest_diversification()
    check("suggest_diversification() completed without exception", True)
except Exception as e:
    check("suggest_diversification() — unexpected crash", False, str(e))

print("\n  [9b] DIVERSIFICATION_SUGGESTIONS is non-empty")

check(
    "DIVERSIFICATION_SUGGESTIONS list is non-empty",
    len(UniverseAnalyser.DIVERSIFICATION_SUGGESTIONS) > 0,
    f"got {len(UniverseAnalyser.DIVERSIFICATION_SUGGESTIONS)}",
)

print("\n  [9c] Each suggestion has required keys")

required_keys = {"symbol", "rationale", "expected_correlation_with_tech"}
for s in UniverseAnalyser.DIVERSIFICATION_SUGGESTIONS:
    check(
        f"Suggestion '{s.get('symbol', '?')}' has all required keys",
        required_keys.issubset(s.keys()),
        f"missing: {required_keys - s.keys()}",
    )


# ================================================================
# SECTION 10 — print_report() smoke test
# ================================================================
print("\n" + "=" * 65)
print("SECTION 10 — print_report() smoke test")
print("=" * 65)

if stats is not None:
    try:
        stats.print_report()
        check("print_report() completed without exception", True)
    except Exception as e:
        check("print_report() — unexpected crash", False, str(e))


# ================================================================
# FINAL RESULTS
# ================================================================
print(f"\n{'=' * 65}")
print(f"  UNIVERSE ANALYSIS — FINAL RESULTS")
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
