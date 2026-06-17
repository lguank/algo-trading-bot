"""
Walk-Forward Validation Module.

WHY THIS MODULE EXISTS — HONEST CONTEXT:
The confluence weights in MultiIndicatorStrategy were selected based on
financial intuition and practitioner convention, NOT optimised on the
backtest data. This is documented explicitly in multi_indicator_strategy.py.

HOWEVER: Even intuition-based weights are a form of fitting if you observed
the data before setting them. This module implements walk-forward validation
to provide an honest, partially out-of-sample performance estimate.

WHAT WALK-FORWARD VALIDATION DOES:
- Splits the data into sequential train/test windows
- Strategy parameters are FIXED (weights do not change between windows)
- Measures performance on TEST windows only (unseen data)
- The concatenated test-window performance is the honest performance estimate

LIMITATION: With only 1 year of data, walk-forward windows are small.
A proper walk-forward study requires 5-10 years of data.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.helpers import calculate_max_drawdown, calculate_sharpe_ratio

# === DATA CLASSES ===


@dataclass
class WalkForwardWindow:
    """
    Results for a single train/test window

    Why separate train and test?
    - Train period = Indicator warms up, strategy uses historical data
    - Test period = Performance measured on data NOT seen during warm-up
    - Only test-period metrics are reported as honest out-of-sample results

    Attributes:
    window_id:              Sequential window number (1-indexed)
    train_start/end:        Warm-up period (indicator calculation only)
    test_start/end:         Period on which performance is measured
    strategy_return_pct:    Strategy return in TEST period only
    benchmark_return_pct:   SPY return in same TEST period
    sharpe:                 Sharpe ratio on TEST period only
    max_drawdown_pct:       Max drawdown in TEST period only
    num_trades:             Trades executed in TEST period
    notes:                  Any data quality warnings for this window

    """

    window_id: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    train_days: int
    test_days: int
    strategy_return_pct: float
    benchmark_return_pct: float
    excess_return_pct: float
    sharpe: float
    max_drawdown_pct: float
    num_trades: int
    notes: str = ""


@dataclass
class WalkForwardResult:
    """
    Aggregated results across all windows

    Why compound across windows instead of averaging?
    - Simple averaging overstates performance
    - Compounding reflects real P&L path if windows were traded sequentially
    """

    windows: List[WalkForwardWindow]

    # Honest out-of-sample aggregations
    oos_total_return_pct: float
    oos_sharpe: float
    oos_max_drawdown_pct: float
    oos_win_rate_pct: float  # % of windows where strategy beats benchmark

    # Comparison with in-sample
    in_sample_sharpe: float
    sharpe_degradation_pct: float  # (oos_sharpe - is_sharpe) / is_sharpe

    def print_summary(self) -> None:
        print(f"\n{'=' * 70}")
        print(f"  WALK-FORWARD VALIDATION RESULTS")
        print(f"  Out-of-Sample Performance Estimate")
        print(f"{'=' * 70}")

        print(f"\n  WINDOW-BY-WINDOW RESULTS (TEST PERIODS ONLY):")
        print(
            f"  {'Win':>4} {'Test Period':<24} {'Days':>5} "
            f"{'Strat':>8} {'SPY':>8} {'Excess':>8} "
            f"{'Sharpe':>8} {'MDD':>8}"
        )
        print(f"  {'-' * 73}")

        for w in self.windows:
            test_period = f"{w.test_start.strftime('%Y-%m-%d')} to " f"{w.test_end.strftime('%Y-%m-%d')}"
            flag = "⚠" if w.notes else " "
            print(
                f"  {flag}{w.window_id:>3} {test_period:<24} {w.test_days:>5} "
                f"{w.strategy_return_pct:>+7.2f}% "
                f"{w.benchmark_return_pct:>+7.2f}% "
                f"{w.excess_return_pct:>+7.2f}% "
                f"{w.sharpe:>8.3f} "
                f"{w.max_drawdown_pct:>+7.2f}%"
            )

        print(f"\n  AGGREGATE OUT-OF-SAMPLE STATISTICS:")
        print(f"  {'OOS Total Return':<40} {self.oos_total_return_pct:>+10.2f}%")
        print(f"  {'OOS Sharpe Ratio':<40} {self.oos_sharpe:>10.3f}")
        print(f"  {'OOS Max Drawdown':<40} {self.oos_max_drawdown_pct:>+10.2f}%")
        print(f"  {'Windows Beating Benchmark':<40} " f"{self.oos_win_rate_pct:>10.1f}%")

        print(f"\n  IN-SAMPLE vs OUT-OF-SAMPLE COMPARISON:")
        print(f"  {'In-Sample Sharpe (full backtest)':<40} " f"{self.in_sample_sharpe:>10.3f}")
        print(f"  {'Out-of-Sample Sharpe':<40} {self.oos_sharpe:>10.3f}")
        print(f"  {'Sharpe Degradation':<40} " f"{self.sharpe_degradation_pct:>+10.1f}%")

        print(f"\n  HONEST INTERPRETATION:")
        self._honest_interpretation()
        print(f"{'=' * 70}")

    def _honest_interpretation(self) -> None:
        """
        Honest assessment of the Sharpe degradation

        Degradation thresholds (practitioner convention):
        - > -20%: acceptable, common for any tuned strategy
        - -20% to -50%: moderate overfitting, use OOS Sharpe as estimate
        - < -50%: significant overfitting, in-sample results are misleading
        """
        deg = self.sharpe_degradation_pct

        if deg < -50:
            print(
                f"  ✗ SIGNIFICANT OVERFITTING DETECTED: OOS Sharpe is "
                f"{abs(deg):.0f}% lower than in-sample. The in-sample "
                f"backtest results are materially optimistic. The strategy "
                f"has limited predictive validity on unseen data."
            )
        elif deg < -20:
            print(
                f"  ⚠ MODERATE DEGRADATION ({abs(deg):.0f}%): Some overfitting "
                f"is present. This is common and expected for any tuned "
                f"strategy. The OOS Sharpe of {self.oos_sharpe:.3f} is the "
                f"more honest performance estimate."
            )
        elif deg < 0:
            print(
                f"  ~ MILD DEGRADATION ({abs(deg):.0f}%): Strategy shows "
                f"reasonable stability. OOS Sharpe {self.oos_sharpe:.3f} "
                f"is close to in-sample, suggesting limited overfitting."
            )
        else:
            print(
                f"  ✓ OOS SHARPE ({self.oos_sharpe:.3f}) >= IN-SAMPLE "
                f"({self.in_sample_sharpe:.3f}). Strategy appears robust. "
                f"However, verify this is not driven by a single lucky window."
            )

        if self.oos_win_rate_pct < 50:
            print(
                f"  ✗ Strategy beat benchmark in only "
                f"{self.oos_win_rate_pct:.0f}% of test windows. "
                f"Performance is inconsistent."
            )


# === WALK FORWARD VALIDATOR ===
class WalkForwardValidator:
    """
    Implements anchored and rolling walk-forward validation

    Two modes
    1) Anchored (expanding window): Train always starts at Day 1. Good when data is limited. Each test window uses
    all preceding data

    2) Rolling (sliding window): Train window has fixed length. Better for detecting strategy decay over time.
    Requires 3-4 years of data minimum

    FOR THIS PROJECT:
    Used ANCHORED mode given data set
    """

    ANCHORED = "anchored"
    ROLLING = "rolling"

    def __init__(
        self,
        strategy,  # Any base strategy subclass (E.g. MultiIndicatorStrategy)
        mode: str = ANCHORED,
        train_months: int = 6,
        test_months: int = 2,
        min_train_days: int = 60,
    ):
        """
        Args:
            strategy: Weights MUST NOT be changed between windows to ensure a genuine out-of-sample evaluation
            train_months: Training period length (months)
            test_months: Test period length (months)
            min_train_days: Minimum trading days needed before first test

        Why not re-optimise weights per window?
        - Optimising our walk forward
        - Fixed weights in out-of-sample will genuinely test the strategy
        """

        self.strategy = strategy
        self.mode = mode
        self.train_months = train_months
        self.test_months = test_months
        self.min_train_days = min_train_days

        print(f"[WalkForward] Initialised | Mode: {mode.upper()} | " f"Train: {train_months}mo | Test: {test_months}mo")
        print(
            f"[WalkForward] IMPORTANT: Strategy weights are FIXED across all "
            f"windows. This is a genuine out-of-sample test, NOT optimisation."
        )

    def run(
        self,
        data: dict[str, pd.DataFrame],
        spy_data: pd.DataFrame,
        in_sample_sharpe: float,
    ) -> WalkForwardResult:
        """
        Run the walk-forward validation

        Args:
            data : Symbol -> Dataframe (from datafetcher)
            spy_data (pd.DataFrame): _description_
            in_sample_sharpe (float): Sharpe from full in-sample backtest (from BackTestResult.sharpe_ratio)

        Returns:
            WalkforwardResult with per-window and aggregate OOS metrics
        """

        # DEFENSIVE GUARD
        if spy_data is None or spy_data.empty:
            print("[WalkForward] ⚠ No SPY data provided. Benchmark returns will be 0.")
            spy_data = pd.DataFrame(columns=["Close"], index=pd.DatetimeIndex([]))

        all_dates = self._get_sorted_data(data)

        if len(all_dates) < self.min_train_days + 20:
            raise ValueError(
                f"[WalkForward] Insufficient data. "
                f"Have {len(all_dates)} days, need at least "
                f"{self.min_train_days + 20}. "
                f"Walk-forward requires more historical data than a simple backtest."
            )

        windows_config = self._build_windows(all_dates)

        if len(windows_config) == 0:
            raise ValueError(
                "[WalkForward] Could not construct any valid train/test windows. "
                "Try reducing train_months or test_months, or use more data."
            )

        print(f"\n[WalkForward] Running {len(windows_config)} windows...")

        window_results = []
        for i, (train_end_date, test_start_date, test_end_date) in enumerate(windows_config):
            result = self._run_single_window(
                window_id=i + 1,
                data=data,
                spy_data=spy_data,
                all_dates=all_dates,
                train_end=train_end_date,
                test_start=test_start_date,
                test_end=test_end_date,
            )
            window_results.append(result)
            print(
                f"  Window {i + 1}: Test {test_start_date.date()} → "
                f"{test_end_date.date()} | "
                f"Strat: {result.strategy_return_pct:+.2f}% | "
                f"SPY: {result.benchmark_return_pct:+.2f}% | "
                f"Sharpe: {result.sharpe:.3f}"
            )

        return self._aggregate(window_results, in_sample_sharpe)

    # === PRIVATE HELPERS ===
    def _get_sorted_data(self, data: dict[str, pd.DataFrame]) -> List:
        """
        Get sorted union of all dates across all symbols
        """
        all_dates: set = set()
        for df in data.values():
            all_dates.update(df.index)
        return sorted(all_dates)

    def _build_windows(self, all_dates: list) -> List[tuple]:
        """
        Build (train_end, test_start, test_end) tuples

        ANCHORED: train always start at all_dates[0]
        ROLLING: train has fixed length = train_months

        Why 21 trading days per month
        - By approximation, 252/12 gives about 21
        """

        windows = []
        n = len(all_dates)
        days_per_month = 21
        train_days = self.train_months * days_per_month
        test_days = self.test_months * days_per_month

        if self.mode == self.ROLLING:
            start = train_days
            while start + test_days <= n:
                train_end = all_dates[start - 1]
                test_start = all_dates[start]
                test_end_idx = min(start + test_days - 1, n - 1)
                test_end = all_dates[test_end_idx]
                windows.append((train_end, test_start, test_end))
                start += test_days
        else:
            # ANCHORED
            test_start_idx = train_days
            while test_start_idx + test_days <= n:
                train_end = all_dates[test_start_idx - 1]
                test_start = all_dates[test_start_idx]
                test_end_idx = min(test_start_idx + test_days - 1, n - 1)
                test_end = all_dates[test_end_idx]
                windows.append((train_end, test_start, test_end))
                test_start_idx += test_days

        return windows

    def _run_single_window(
        self,
        window_id: int,
        data: dict[str, pd.DataFrame],
        spy_data: pd.DataFrame,
        all_dates: list,
        train_end: datetime,
        test_start: datetime,
        test_end: datetime,
    ) -> WalkForwardWindow:
        """
        Run base strategy on single window

        Why pass all data up to test_end rather than just the test window?
        - Indicators require warm up data before test period
        - Passing only test data will give NaN indicators for early test bars
        """

        notes = ""

        # Include training data for indicators to warm up
        filtered_data = {}
        for symbol, df in data.items():
            window_df = df[df.index <= test_end]
            if len(window_df) > 0:
                filtered_data[symbol] = window_df

        if not filtered_data:
            notes = "No data in window"
            return self._empty_window(window_id, train_end, test_start, test_end, notes)

        try:
            # Strategy weights not changed for genuine OOS evaluation
            result = self.strategy.backtest(filtered_data)
        except Exception as e:
            notes = f"Backtest error: {e}"
            return self._empty_window(window_id, train_end, test_start, test_end, notes)

        # Extract TEST period performance ONLY
        portfolio_hist = result.portfolio_history
        test_mask = (portfolio_hist.index >= test_start) & (portfolio_hist.index <= test_end)
        test_nav = portfolio_hist[test_mask]

        if len(test_nav) < 5:
            notes = f"Only {len(test_nav)} test days — unreliable"

        if len(test_nav) > 1:
            strat_ret = (test_nav.iloc[-1] / test_nav.iloc[0] - 1) * 100
            test_returns = test_nav.pct_change().dropna()
            # Reuse helpers for consistency
            sharpe = calculate_sharpe_ratio(test_returns)
            mdd = float(calculate_max_drawdown(test_nav)) * 100
        else:
            strat_ret = 0.0
            sharpe = 0.0
            mdd = 0.0

        # Benchmark return in same test window
        spy_test = spy_data[(spy_data.index >= test_start) & (spy_data.index <= test_end)]
        spy_close = spy_test["Close"] if not spy_test.empty and "Close" in spy_test.columns else pd.Series(dtype=float)
        bench_ret = (spy_close.iloc[-1] / spy_close.iloc[0] - 1) * 100 if len(spy_close) > 1 else 0.0

        if self.mode == self.ROLLING:
            train_days_needed = self.train_months * 21
            train_end_idx = all_dates.index(train_end)
            train_start_idx = max(0, train_end_idx - train_days_needed + 1)
            calculated_train_start = all_dates[train_start_idx]
        else:
            calculated_train_start = all_dates[0]

        train_days_count = len([d for d in all_dates if d <= train_end])
        test_days_count = len([d for d in all_dates if test_start <= d <= test_end])

        def _to_py(dt):
            return dt.to_pydatetime() if hasattr(dt, "to_pydatetime") else dt

        return WalkForwardWindow(
            window_id=window_id,
            train_start=_to_py(calculated_train_start),
            train_end=_to_py(train_end),
            test_start=_to_py(test_start),
            test_end=_to_py(test_end),
            train_days=train_days_count,
            test_days=test_days_count,
            strategy_return_pct=float(strat_ret),
            benchmark_return_pct=float(bench_ret),
            excess_return_pct=float(strat_ret - bench_ret),
            sharpe=sharpe,
            max_drawdown_pct=mdd,
            num_trades=result.total_trades,
            notes=notes,
        )

    def _aggregate(
        self,
        windows: list[WalkForwardWindow],
        in_sample_sharpe: float,
    ) -> WalkForwardResult:
        if not windows:
            raise ValueError("[WalkForward] No window results to aggregate")

        oos_returns = [w.strategy_return_pct for w in windows]
        oos_sharpes = [w.sharpe for w in windows if w.sharpe != 0]

        compound_return = 1.0
        for r in oos_returns:
            compound_return *= 1 + r / 100

        oos_total = (compound_return - 1) * 100

        oos_sharpe = float(np.mean(oos_sharpes)) if oos_sharpes else 0.0
        max_loss_magnitude = max((abs(w.max_drawdown_pct) for w in windows), default=0.0)
        oos_mdd = -max_loss_magnitude

        beat_benchmark = sum(1 for w in windows if w.excess_return_pct > 0)
        win_rate = (beat_benchmark / len(windows)) * 100

        degradation = ((oos_sharpe - in_sample_sharpe) / abs(in_sample_sharpe) * 100) if in_sample_sharpe != 0 else 0.0

        return WalkForwardResult(
            windows=windows,
            oos_total_return_pct=oos_total,
            oos_sharpe=oos_sharpe,
            oos_max_drawdown_pct=oos_mdd,
            oos_win_rate_pct=win_rate,
            in_sample_sharpe=in_sample_sharpe,
            sharpe_degradation_pct=degradation,
        )

    def _empty_window(
        self,
        window_id: int,
        train_end,
        test_start,
        test_end,
        notes: str,
    ) -> WalkForwardWindow:
        """
        Return a zeroed WalkForwardWindow when window cannot be computed
        """

        now = datetime.now()

        def _to_py(dt):
            if isinstance(dt, datetime):
                return dt
            return dt.to_pydatetime() if hasattr(dt, "to_pydatetime") else now

        return WalkForwardWindow(
            window_id=window_id,
            train_start=now,
            train_end=_to_py(train_end),
            test_start=_to_py(test_start),
            test_end=_to_py(test_end),
            train_days=0,
            test_days=0,
            strategy_return_pct=0.0,
            benchmark_return_pct=0.0,
            excess_return_pct=0.0,
            sharpe=0.0,
            max_drawdown_pct=0.0,
            num_trades=0,
            notes=notes,
        )
