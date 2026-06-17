"""
Drawdown Attribution Analysis Module.

HONEST CONTEXT:
The original backtest reports a -17.04% maximum drawdown as a single
statistic with no context. This is insufficient for any professional
evaluation. Questions a fund manager would immediately ask:

1. WHEN did the drawdown occur?
   - During a market-wide selloff? (systematic risk, not skill)
   - During flat/sideways markets? (strategy-specific weakness)

2. HOW LONG did the drawdown last?
   - Recovery time is often more important than depth
   - A -17% drawdown recovering in 5 days differs greatly from
     one taking 8 months to recover

3. WHAT CAUSED IT?
   - Single large loss? (concentration risk)
   - Gradual erosion? (signal decay)

4. HOW DOES IT COMPARE TO SPY?
   - If SPY dropped -20% concurrently, -17% is outperformance
   - If SPY was flat while strategy dropped -17%, that is a red flag

This module provides all of the above analysis.

Design Philosophy:
- Delegates Sharpe and max drawdown to src.utils.helpers (DRY)
- Defensive: handles edge cases (no drawdowns, unrecovered periods)
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional

import numpy as np
import pandas as pd

from src.utils.helpers import calculate_max_drawdown, safe_divide

# === DATA CLASSES ===


@dataclass
class DrawdownPeriod:
    """
    Single drawdown event from peak to trough to recovery

    HONEST NOTE: Many backtests report only the maximum drawdown depth.
    The recovery time and underwater period are equally important for
    assessing whether a strategy is viable for real capital allocation.
    A Sharpe of 1.48 with a 12-month underwater period is not the same
    as a Sharpe of 1.48 with a 2-week underwater period.

    Attributes:
        rank:                       1 = worst drawdown by depth
        peak_date / trough_date:    When the drawdown started and bottomed
        recovery_date:              When NAV returned to peak (None if unrecovered)
        drawdown_pct:               Depth as a negative percentage
        days_to_trough:             Trading days from peak to worst point
        days_to_recovery:           Total trading days from peak to recovery
        total_underwater_days:      All days below the prior peak
        concurrent_spy_drawdown_pct: SPY drawdown in same period (attribution)
        likely_cause:               Narrative heuristic (systematic vs idiosyncratic)
    """

    rank: int
    peak_date: datetime
    trough_date: datetime
    recovery_date: Optional[datetime]
    peak_value: float
    trough_value: float
    drawdown_pct: float
    days_to_trough: int
    days_to_recovery: Optional[int]
    total_underwater_days: int
    is_recovered: bool
    concurrent_spy_drawdown_pct: float
    likely_cause: str


@dataclass
class DrawdownReport:
    """
    Full drawdown analysis report

    Key metrics beyond the headline MDD:
    - calmar_ratio:    Annualised return / abs(max drawdown)
                       > 1.0 is acceptable; > 2.0 is strong
    - ulcer_index:     RMS of the drawdown series — penalises long drawdowns
                       more than the Calmar ratio does
    - pct_time_underwater: % of backtest period below peak NAV
                            High values indicate lumpy, inconsistent returns
    """

    max_drawdown_pct: float
    max_drawdown_period: DrawdownPeriod
    top_n_drawdowns: List[DrawdownPeriod]
    avg_drawdown_pct: float
    avg_recovery_days: float
    pct_time_underwater: float
    calmar_ratio: float
    ulcer_index: float
    benchmark_comparison_note: str

    def print_report(self) -> None:
        print(f"\n{'=' * 70}")
        print(f"  DRAWDOWN ATTRIBUTION ANALYSIS")
        print(f"  Beyond the single headline number")
        print(f"{'=' * 70}")

        print(f"\n  SUMMARY STATISTICS:")
        print(f"  {'Maximum Drawdown':<40} {self.max_drawdown_pct:>+10.2f}%")
        print(f"  {'Average Drawdown (top periods)':<40} " f"{self.avg_drawdown_pct:>+10.2f}%")
        print(f"  {'Average Recovery Time':<40} " f"{self.avg_recovery_days:>10.1f} days")
        print(f"  {'% Time Underwater':<40} " f"{self.pct_time_underwater:>10.1f}%")
        print(f"  {'Calmar Ratio':<40} {self.calmar_ratio:>10.3f}")
        print(f"  {'Ulcer Index':<40} {self.ulcer_index:>10.4f}")

        print(f"\n  TOP DRAWDOWN PERIODS:")
        print(
            f"  {'Rank':<5} {'Peak Date':<12} {'Trough Date':<12} "
            f"{'DD%':>8} {'Days DD':>8} {'Recovery':>12} "
            f"{'SPY DD%':>8} {'Recovered':>10}"
        )
        print(f"  {'-' * 75}")

        for dd in self.top_n_drawdowns:
            recovery_str = f"{dd.days_to_recovery}d" if dd.days_to_recovery is not None else "UNRECOVERED"

            recovered_str = "YES" if dd.is_recovered else "NO"
            print(
                f"  {dd.rank:<5} "
                f"{dd.peak_date.strftime('%Y-%m-%d'):<12} "
                f"{dd.trough_date.strftime('%Y-%m-%d'):<12} "
                f"{dd.drawdown_pct:>+7.2f}% "
                f"{dd.days_to_trough:>8} "
                f"{recovery_str:>12} "
                f"{dd.concurrent_spy_drawdown_pct:>+7.2f}% "
                f"{recovered_str:>10}"
            )

        print(f"\n  WORST DRAWDOWN ATTRIBUTION:")
        mdd = self.max_drawdown_period
        print(f"  Peak:           {mdd.peak_date.strftime('%Y-%m-%d')}")
        print(f"  Trough:         {mdd.trough_date.strftime('%Y-%m-%d')}")
        print(f"  Depth:          {mdd.drawdown_pct:+.2f}%")
        print(f"  Days to trough: {mdd.days_to_trough}")
        print(
            f"  Recovery:       "
            + (f"{mdd.days_to_recovery} days" if mdd.is_recovered else "NOT RECOVERED within backtest window")
        )
        print(f"  SPY concurrent: {mdd.concurrent_spy_drawdown_pct:+.2f}%")
        print(f"  Likely cause:   {mdd.likely_cause}")
        print(f"\n  {self.benchmark_comparison_note}")

        print(f"\n  HONEST INTERPRETATION OF -{abs(self.max_drawdown_pct):.2f}% MDD:")
        self._honest_interpretation()
        print(f"{'=' * 70}")

    def _honest_interpretation(self) -> None:
        """Provide honest context for the drawdown figures."""
        if self.pct_time_underwater > 40:
            print(
                f"  ✗ Strategy spent {self.pct_time_underwater:.0f}% of the "
                f"backtest period underwater (below peak NAV). This suggests "
                f"the strong overall return was driven by a small number of "
                f"large winning periods rather than consistent performance."
            )

        if self.calmar_ratio < 1.0:
            print(
                f"  ⚠ Calmar ratio {self.calmar_ratio:.3f} < 1.0. "
                f"The annualised return does not adequately compensate for "
                f"the maximum drawdown experienced."
            )
        else:
            print(
                f"  ✓ Calmar ratio {self.calmar_ratio:.3f} — annualised return "
                f"provides reasonable compensation for drawdown risk."
            )

        if self.max_drawdown_period.concurrent_spy_drawdown_pct < -10:
            print(
                f"  ~ Worst drawdown coincided with SPY down "
                f"{self.max_drawdown_period.concurrent_spy_drawdown_pct:+.2f}%. "
                f"This suggests the drawdown was primarily driven by systematic "
                f"(market-wide) risk rather than strategy-specific failure."
            )
        elif self.max_drawdown_period.concurrent_spy_drawdown_pct > -3:
            print(
                f"  ✗ Worst drawdown occurred while SPY was only "
                f"{self.max_drawdown_period.concurrent_spy_drawdown_pct:+.2f}%. "
                f"This is a strategy-specific failure unrelated to market conditions. "
                f"Examine signal quality during this period."
            )


# === DRAWDOWN ANALYSER ===
class DrawdownAnalyser:
    """
    Comprehensive drawdown analysis with attribution

    Implements:
    - Full drawdown period identification (peak → trough → recovery)
    - Calmar ratio (annualised return / abs(max drawdown))
    - Ulcer index (penalises prolonged drawdowns)
    - Concurrent SPY benchmark comparison for attribution
    - Narrative attribution (systematic vs idiosyncratic)
    """

    def analyse(
        self, portfolio_history: pd.Series, spy_history: pd.Series, strategy_annual_return_pct: float, top_n: int = 5
    ) -> DrawdownReport:
        """
        Run the full drawdown analysis

        Args:
            portfolio_history: Daily portfolio NAV indexed by date
            spy_history: Dailt SPY Closing prices indexed by date (from DataFetcher.get_stock_data)
            strategy_annual_return_pct: Annualised strategy return for Calmar Ratio
            top_n : Number of worst drawdown periods to report

        """

        if len(portfolio_history) < 10:
            raise ValueError("[DrawdownAnalyser] Need at least 10 data points for drawdown analysis")

        running_max = portfolio_history.expanding().max()
        drawdown_series = (portfolio_history - running_max) / running_max

        periods = self._identify_periods(portfolio_history, drawdown_series, spy_history)
        periods.sort(key=lambda x: x.drawdown_pct)

        for i, p in enumerate(periods):
            p.rank = i + 1

        top_periods = periods[:top_n]

        # --- Aggregate metrics ---
        max_dd = float(calculate_max_drawdown(portfolio_history)) * 100
        avg_dd = float(np.mean([p.drawdown_pct for p in top_periods]) if top_periods else 0.0)

        recovery_times = [p.days_to_recovery for p in periods if p.is_recovered and p.days_to_recovery is not None]
        avg_recovery = float(np.mean(recovery_times)) if recovery_times else float("inf")

        # Time underwater
        underwater_days = int((drawdown_series < -0.001).sum())
        pct_underwater = safe_divide(underwater_days * 100, len(drawdown_series), default=0.0)

        # Calmar Ratio
        calmar = safe_divide(strategy_annual_return_pct, abs(max_dd), default=0.0)

        # Ulcer index
        ulcer = float(np.sqrt(drawdown_series**2).mean())

        # Benchmark Comparison Note
        spy_aligned = spy_history.reindex(portfolio_history.index, method="nearest")
        spy_running_max = spy_aligned.expanding().max()
        spy_dd_series = (spy_aligned - spy_running_max) / spy_running_max
        spy_max_dd = float(spy_dd_series.min()) * 100

        bench_note = f"During the same period, SPY experienced a maximum drawdown of " f"{spy_max_dd:+.2f}%. " + (
            "Strategy drawdown was SMALLER than benchmark — suggests some "
            "downside protection, though this must be verified regime-conditionally."
            if abs(max_dd) > abs(spy_max_dd)
            else "Strategy drawdown was LARGER than benchmark — holding SPY passively " "would have reduced drawdown."
        )

        worst = (
            periods[0]
            if periods
            else DrawdownPeriod(
                rank=1,
                peak_date=datetime.now(),
                trough_date=datetime.now(),
                recovery_date=None,
                peak_value=0.0,
                trough_value=0.0,
                drawdown_pct=max_dd,
                days_to_trough=0,
                days_to_recovery=None,
                total_underwater_days=0,
                is_recovered=False,
                concurrent_spy_drawdown_pct=0.0,
                likely_cause="Insufficient data for attribution",
            )
        )

        return DrawdownReport(
            max_drawdown_pct=max_dd,
            max_drawdown_period=worst,
            top_n_drawdowns=top_periods,
            avg_drawdown_pct=avg_dd,
            avg_recovery_days=avg_recovery,
            pct_time_underwater=pct_underwater,
            calmar_ratio=calmar,
            ulcer_index=ulcer,
            benchmark_comparison_note=bench_note,
        )

    # === PRIVATE HELPERS ===

    # FIXED _identify_periods()

    def _identify_periods(self, nav: pd.Series, drawdown_series: pd.Series, spy: pd.Series) -> List[DrawdownPeriod]:
        periods = []
        in_drawdown = False
        peak_idx = 0
        peak_val = float(nav.iloc[0])
        trough_idx = 0
        trough_val = float(nav.iloc[0])

        dates = nav.index
        values = nav.values

        for i in range(1, len(values)):
            current = values[i]

            if not in_drawdown:
                if current >= peak_val:
                    peak_idx = i
                    peak_val = current
                else:
                    in_drawdown = True
                    trough_idx = i
                    trough_val = current

            else:
                if current <= trough_val:
                    trough_idx = i
                    trough_val = current

                elif current >= peak_val:
                    # Full recovery
                    period = self._build_period(
                        nav=nav,
                        spy=spy,
                        peak_idx=peak_idx,
                        trough_idx=trough_idx,
                        recovery_idx=i,
                        dates=dates,
                        peak_val=peak_val,
                        trough_val=trough_val,
                    )
                    periods.append(period)
                    in_drawdown = False
                    peak_idx = i
                    peak_val = current
                    trough_val = current

        # Handle unrecovered drawdown at end of data
        if in_drawdown:
            period = self._build_period(
                nav=nav,
                spy=spy,
                peak_idx=peak_idx,
                trough_idx=trough_idx,
                recovery_idx=None,
                dates=dates,
                peak_val=peak_val,
                trough_val=trough_val,
            )
            periods.append(period)

        return periods

    def _build_period(
        self,
        nav: pd.Series,
        spy: pd.Series,
        peak_idx: int,
        trough_idx: int,
        recovery_idx: Optional[int],
        dates,
        peak_val: float,
        trough_val: float,
    ) -> DrawdownPeriod:
        """
        Construct Drawdown period dataclass from raw indices

        Concurrent SPY Comparison
        - Distinguishes systematic drawdowns from idiosyncratic ones
        - If SPY fell significantlty too, strategy is not uniquely at fault
        - If SPY was flat, proves a strategy-specific failure
        """

        def _to_py(dt):
            return dt.to_pydatetime() if hasattr(dt, "to_pydatetime") else dt

        peak_date = dates[peak_idx]
        trough_date = dates[trough_idx]
        recovery_date = dates[recovery_idx] if recovery_idx is not None else None

        dd_pct = safe_divide((trough_val - peak_val) * 100, peak_val, default=0.0)
        days_to_trough = trough_idx - peak_idx
        days_to_recovery = recovery_idx - peak_idx if recovery_idx is not None else None
        total_underwater = recovery_idx - peak_idx if recovery_idx is not None else len(dates) - peak_idx

        # Concurrent SPY drawdown in same peak-to-trough window
        spy_aligned = spy.reindex(nav.index, method="nearest")
        try:
            spy_peak_val = float(spy_aligned.loc[peak_date])
            spy_trough_val = float(spy_aligned.loc[trough_date])
            spy_dd = safe_divide((spy_trough_val - spy_peak_val) * 100, spy_peak_val, default=0.0)

        except (KeyError, TypeError):
            spy_dd = 0.0

        # Narrative attribution heuristic
        if spy_dd < -5:
            cause = (
                f"Systematic market selloff (SPY concurrently down {spy_dd:+.1f}%). "
                f"Strategy losses primarily driven by broad market decline."
            )
        elif abs(spy_dd) < 2:
            cause = (
                f"Idiosyncratic strategy loss (SPY approx flat at {spy_dd:+.1f}%). "
                f"Strategy-specific signal failure, not market-driven. "
                f"Review which indicators generated signals in this period."
            )
        else:
            cause = (
                f"Mixed — moderate market weakness (SPY {spy_dd:+.1f}%) combined " f"with potential signal degradation."
            )

        return DrawdownPeriod(
            rank=0,  # Assigned later by analyse()
            peak_date=_to_py(peak_date),
            trough_date=_to_py(trough_date),
            recovery_date=_to_py(recovery_date) if recovery_date is not None else None,
            peak_value=peak_val,
            trough_value=trough_val,
            drawdown_pct=dd_pct,
            days_to_trough=days_to_trough,
            days_to_recovery=days_to_recovery,
            total_underwater_days=total_underwater,
            is_recovered=recovery_idx is not None,
            concurrent_spy_drawdown_pct=spy_dd,
            likely_cause=cause,
        )
