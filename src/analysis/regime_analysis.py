"""
Market Regime Analysis Module.

HONEST LIMITATION NOTE:
This module exists because the original backtest reported a 31.56% return
and 1.479 Sharpe WITHOUT comparing against a passive SPY benchmark.
That omission is a significant analytical flaw — a strategy that simply
buys and holds SPY in a bull market can produce similar numbers with zero
sophistication. This module corrects that.

What this module provides:
1. Benchmark-relative performance (alpha vs beta decomposition)
2. Market regime classification (bull/bear/sideways/volatile)
3. Regime-conditional strategy performance breakdown
4. Rolling Sharpe to show consistency vs lucky periods

Design Philosophy:
- Pure analysis layer — no trading logic, no portfolio state
- Delegates all reusable math to src.utils.helpers (DRY principle)
- Defensive: every public method handles empty/misaligned data gracefully
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.helpers import calculate_max_drawdown, calculate_sharpe_ratio, safe_divide

# === DATA CLASSES ===


@dataclass
class RegimeStats:
    """
    Performance statistics for a given market regime.

    Why separate by regime?
    - Strategy with Sharpe 1.48 in bull market may have Sharpe -0.5 in bear market
    - Regime-conditional stats revelas if straetgy has genuine skill or just riding market direction
    """

    regime_name: str
    start_date: datetime
    end_date: datetime
    duration_days: int
    strategy_return_pct: float
    benchmark_return_pct: float
    alpha_pct: float
    strategy_sharpe: float
    benchmark_sharpe: float
    strategy_max_dd: float
    benchmark_max_dd: float
    num_trades: int


@dataclass
class BenchmarkComparison:
    """
    Overall performance comparison between strategy and benchmark.

    CONTEXT
    Raw backtest numbers are computed in isolation. This class provides the numbers that help determine
    - Did strategy beat a passive SPY investment?
    - Information ratio (Active return / tracking error) to see if outperformance is due to skill or luck
    - Sharpe driven by market meta or consistent edge across regimes
    """

    strategy_total_return_pct: float
    benchmark_total_return_pct: float
    excess_return_pct: float  # Naive alpha

    strategy_sharpe: float
    benchmark_sharpe: float

    beta: float
    alpha_annualised_pct: float  # Jensen Alpha

    information_ratio: float
    correlation_with_benchmark: float

    strategy_max_dd: float
    benchmark_max_dd: float

    # Regime breakdown
    regime_stats: List[RegimeStats]

    # Rolling metrics
    rolling_sharpe_30d: pd.Series
    rolling_sharpe_90d: pd.Series
    rolling_alpha_30d: pd.Series

    def print_comparison(self) -> None:
        """
        Print the honest comparison table
        """
        print(f"\n{'=' * 65}")
        print(f"  STRATEGY vs BENCHMARK COMPARISON")
        print(f"  HONEST ASSESSMENT — Read carefully")
        print(f"{'=' * 65}")
        print(f"  {'Metric':<35} {'Strategy':>12} {'SPY (Passive)':>12}")
        print(f"  {'-' * 59}")
        print(
            f"  {'Total Return':<35} "
            f"{self.strategy_total_return_pct:>+11.2f}% "
            f"{self.benchmark_total_return_pct:>+11.2f}%"
        )
        print(f"  {'Excess Return (vs SPY)':<35} " f"{self.excess_return_pct:>+11.2f}% " f"{'N/A':>12}")
        print(f"  {'Sharpe Ratio':<35} " f"{self.strategy_sharpe:>12.3f} " f"{self.benchmark_sharpe:>12.3f}")
        print(f"  {'Max Drawdown':<35} " f"{self.strategy_max_dd:>+11.2f}% " f"{self.benchmark_max_dd:>+11.2f}%")
        print(f"  {'Beta (market sensitivity)':<35} " f"{self.beta:>12.3f} " f"{'1.000':>12}")
        print(f"  {'Jensen Alpha (annualised)':<35} " f"{self.alpha_annualised_pct:>+11.2f}% " f"{'0.00%':>12}")
        print(f"  {'Information Ratio':<35} " f"{self.information_ratio:>12.3f} " f"{'N/A':>12}")
        print(f"  {'Correlation with SPY':<35} " f"{self.correlation_with_benchmark:>12.3f} " f"{'1.000':>12}")
        print(f"{'=' * 65}")
        self._print_honest_verdict()

    def _print_honest_verdict(self) -> None:
        """
        Printing honest assessment of what the numbers mean
        """
        print(f"\n HONEST VERDICT:")

        if self.beta > 0.8:
            print(
                f"  ⚠  High beta ({self.beta:.2f}) — A significant portion of the "
                f"strategy's return is explained by market exposure, not skill. "
                f"In a bear market, this strategy would likely underperform."
            )

        elif 0.3 <= self.beta <= 0.8:
            print(
                f"  ℹ  Moderate beta ({self.beta:.2f}) — Strategy balances market exposure "
                f"with independent returns. It will capture market uptrends while offering "
                f"partial downside cushioning."
            )

        elif self.beta < 0.3:
            print(
                f"  ✓  Low beta ({self.beta:.2f}) — Strategy shows genuine "
                f"market-neutrality. Returns are less dependent on market direction."
            )

        if self.excess_return_pct > 5:
            print(
                f"  ✓  Meaningful excess return ({self.excess_return_pct:+.2f}%) "
                f"over passive SPY. However, this must be validated out-of-sample."  # Means needing to test strategy on fresh historical data never seen before
            )

        elif 0 <= self.excess_return_pct <= 5:
            print(
                f"  ⚠  Marginal excess return ({self.excess_return_pct:+.2f}%) "
                f"over passive SPY. Be careful: transaction costs and slippage in live "
                f"trading could easily erase this small edge."
            )

        elif self.excess_return_pct < 0:
            print(
                f"  ✗  Strategy UNDERPERFORMED passive SPY by "
                f"{abs(self.excess_return_pct):.2f}%. A passive index fund "
                f"would have been superior with lower transaction costs."
            )

        if self.information_ratio > 0.5:
            print(f"  ✓  Information ratio {self.information_ratio:.3f} — " f"Acceptable active management efficiency.")

        else:
            print(
                f"  ⚠  Information ratio {self.information_ratio:.3f} — "
                f"Low active management efficiency. High tracking error "
                f"relative to alpha generated."
            )

        strat_loss_magnitude = abs(self.strategy_max_dd)
        bench_loss_magnitude = abs(self.benchmark_max_dd)

        if strat_loss_magnitude > bench_loss_magnitude:
            print(
                f"  ⚠  Higher Risk Profile — The strategy's maximum drawdown ({self.strategy_max_dd:.2f}%) "
                f"was deeper than SPY ({self.benchmark_max_dd:.2f}%). You are taking on excess tail-risk."
            )
        elif strat_loss_magnitude < bench_loss_magnitude:
            print(
                f"  ✓  Superior Downside Protection — The strategy kept maximum drawdown restricted to "
                f"{self.strategy_max_dd:.2f}% vs SPY's deeper drop of {self.benchmark_max_dd:.2f}%."
            )


# === REGIME CLASSIFIER ===


class RegimeClassifier:
    """
    Classification of market regimes from price data

    Regime definitions (practioners-standard)
    - BULL: SPY 50-day SMA > 200-day SMA and 20-day return > +3%
    - BEAR: SPY 50-day SMA < 200-day SMA and 20-day return < -3%
    - VOLATILE: 20-day realised volatility > 25% annualised
    - SIDEWAYS: Everything else

    IMPORTANCE
    Most momentum/trend strategies perform well in BULL markets and poorly in a BEAR or SIDEWAYS market. A high
    Sharpe computated within a BULL market does not represent real-world performance across all full market cycles
    """

    BULL = "BULL"
    BEAR = "BEAR"
    VOLATILE = "VOLATILE"
    SIDEWAYS = "SIDEWAYS"

    def __init__(
        self,
        vol_threshold_annualised: float = 0.25,
        trend_return_threshold: float = 0.03,
        sma_short: int = 50,
        sma_long: int = 200,
    ):
        """
        Args:
            vol_threshold_annualised: Annualised volatility above which, a day is classified as volatile
            trend_return_threshold: 20-day return for BULL or BEAR
            sma_short: Short SMA period for trend detection
            sma_long : Long SMA period for trend detection
        """

        self.vol_threshold = vol_threshold_annualised
        self.trend_threshold = trend_return_threshold
        self.sma_short = sma_short
        self.sma_long = sma_long

    def classify(self, spy_data: pd.DataFrame) -> pd.Series:
        """
        Classify each day into market regime

        Args:
            spy_data: Dataframe with at least a "Close" column for SPY

        Returns:
            pd.Series of regime labels indexed by date
        """

        close = spy_data["Close"]

        # Minimum data guard
        min_required = self.sma_long + 20
        if len(close) < min_required:
            print(
                f"[RegimeClassifier] ⚠ Only {len(close)} days of data. "
                f"Need {min_required} for reliable regime classification. "
                f"Regime analysis will be limited."
            )

        # Trend component
        sma_s = close.rolling(self.sma_short).mean()
        sma_l = close.rolling(self.sma_long).mean()
        trend_bullish = sma_s > sma_l

        # 20 day return to measure momentum
        return_20d = close.pct_change(20)

        # Volatility component
        # 20-day rolling realised volatility, annualised
        daily_returns = close.pct_change()
        realised_vol = daily_returns.rolling(20).std() * np.sqrt(252)

        # Classify each date
        regimes = pd.Series(index=close.index, dtype=str)

        for date in close.index:
            vol = realised_vol.get(date, np.nan)
            is_bull_trend = bool(trend_bullish.get(date, False))
            ret_20 = return_20d.get(date, np.nan)

            if pd.isna(vol) or pd.isna(ret_20):
                regimes[date] = self.SIDEWAYS
                continue

            if vol > self.vol_threshold:
                regimes[date] = self.VOLATILE

            elif is_bull_trend and ret_20 > self.trend_threshold:
                regimes[date] = self.BULL

            elif not is_bull_trend and ret_20 < -self.trend_threshold:
                regimes[date] = self.BEAR

            else:
                regimes[date] = self.SIDEWAYS

        return regimes

    def summarise_regimes(self, regimes: pd.Series) -> dict[str, int]:
        return dict(regimes.value_counts())


# === BENCHMARK ANALYSER ===


class BenchmarkAnalyser:
    """
    Compare strategy performance against SPY benchmark

    IMPORTANT HONEST LIMITATION
    Beta and Jensen's Alpha computed here uses OLS regression of daily returns. This is a CAPM decomposition, assuming
    - Returns are normally distributed (Existence of fat tails)
    - A single factor explains all systematic risk
    - Relationship is stable over time

    For a better attribution, we should use the Fama Frech 5 Model.
    """

    TRADING_DAYS = 252

    def __init__(self, risk_free_rate: float = 0.05):
        """
        Args:
            risk_free_rate: Annual risk free rate (Approxiamtely Fed fund rate)

        IMPORTANT
        Risk free rate should be updated if the backtest period changes significantly
        """

        self.risk_free_rate = risk_free_rate
        self.daily_rf = (1 + risk_free_rate) ** (1 / self.TRADING_DAYS) - 1

    # regime_analysis.py

    def analyse(
        self,
        strategy_portfolio_history: pd.Series,
        spy_price_history: pd.Series,
    ) -> BenchmarkComparison:
        """
        Run full benchmark comparison.

        Args:
            strategy_portfolio_history: Daily portfolio NAV indexed by date
            spy_price_history:          Daily SPY closing prices indexed by date

        Returns:
            BenchmarkComparison with all metrics calculated
        """
        common_dates = strategy_portfolio_history.index.intersection(spy_price_history.index)

        if len(common_dates) == 0:
            raise ValueError(
                "[BenchmarkAnalyser] Strategy and benchmark have no overlapping "
                "dates. Check that both series use the same date index."
            )

        strat = strategy_portfolio_history.loc[common_dates].sort_index()
        spy = spy_price_history.loc[common_dates].sort_index()

        # Daily returns
        strat_returns = strat.pct_change().dropna()
        spy_returns = spy.pct_change().dropna()

        # Re-align after pct_change drops first row
        common_idx = strat_returns.index.intersection(spy_returns.index)
        strat_returns = strat_returns.loc[common_idx]
        spy_returns = spy_returns.loc[common_idx]

        # Total returns
        strat_total = ((strat.iloc[-1] / strat.iloc[0]) - 1) * 100
        spy_total = ((spy.iloc[-1] / spy.iloc[0]) - 1) * 100
        excess = strat_total - spy_total

        # Sharpe Ratios
        strat_sharpe = calculate_sharpe_ratio(strat_returns, risk_free_rate=self.risk_free_rate)
        spy_sharpe = calculate_sharpe_ratio(spy_returns, risk_free_rate=self.risk_free_rate)

        # Beta and Jensen's Alpha via OLS
        beta, alpha_annual = self._beta_alpha(strat_returns, spy_returns)

        # Information Ratio
        active_returns = strat_returns - spy_returns
        ir = safe_divide(
            active_returns.mean() * self.TRADING_DAYS,
            active_returns.std() * np.sqrt(self.TRADING_DAYS),
            default=0.0,
        )

        # Correlation
        correlation = float(strat_returns.corr(spy_returns))

        # Max Drawdown (multiplied by 100 for percentage display)
        strat_mdd = float(calculate_max_drawdown(strat)) * 100
        spy_mdd = float(calculate_max_drawdown(spy)) * 100

        # Classify regimes from SPY data
        spy_df = spy.to_frame(name="Close")
        classifier = RegimeClassifier()
        regimes = classifier.classify(spy_df)
        aligned_regimes = regimes.loc[common_idx]

        # Rolling metrics
        rolling_sharpe_30 = self._rolling_sharpe(strat_returns, 30)
        rolling_sharpe_90 = self._rolling_sharpe(strat_returns, 90)
        rolling_alpha_30 = self._rolling_alpha(strat_returns, spy_returns, 30)

        # Regime breakdown
        regime_stats = self._regime_breakdown(strat_returns, spy_returns, strat, spy, aligned_regimes)

        return BenchmarkComparison(
            strategy_total_return_pct=float(strat_total),
            benchmark_total_return_pct=float(spy_total),
            excess_return_pct=float(excess),
            strategy_sharpe=strat_sharpe,
            benchmark_sharpe=spy_sharpe,
            beta=beta,
            alpha_annualised_pct=alpha_annual * 100,
            information_ratio=ir,
            correlation_with_benchmark=correlation,
            strategy_max_dd=strat_mdd,
            benchmark_max_dd=spy_mdd,
            regime_stats=regime_stats,
            rolling_sharpe_30d=rolling_sharpe_30,
            rolling_sharpe_90d=rolling_sharpe_90,
            rolling_alpha_30d=rolling_alpha_30,
        )

    def print_regime_analyser(self, comparison: BenchmarkComparison) -> None:
        """
        Print regime-conditional performance table
        """
        print(f"\n{'=' * 75}")
        print(f"  REGIME-CONDITIONAL PERFORMANCE BREAKDOWN")
        print(f"  CAVEAT: With 1 year of data, bear/volatile regimes may have very")
        print(f"  few observations. Do not over-interpret sparse regime results.")
        print(f"{'=' * 75}")
        print(
            f"  {'Regime':<12} {'Days':>6} {'Strat Ret':>10} "
            f"{'SPY Ret':>10} {'Alpha':>8} {'Strat SR':>10} {'SPY SR':>8}"
        )
        print(f"  {'-' * 64}")

        for rs in comparison.regime_stats:
            print(
                f"  {rs.regime_name:<12} {rs.duration_days:>6} "
                f"{rs.strategy_return_pct:>+9.2f}% "
                f"{rs.benchmark_return_pct:>+9.2f}% "
                f"{rs.alpha_pct:>+7.2f}% "
                f"{rs.strategy_sharpe:>10.3f} "
                f"{rs.benchmark_sharpe:>8.3f}"
            )

        print(f"{'=' * 75}")

    # === PRIVATE HELPERS ===
    def _beta_alpha(self, strat_returns: pd.Series, mkt_returns: pd.Series) -> tuple[float, float]:
        """
        OLS Regression: strat_excess = alpha + beta * mkt_excess + error

        Returns:
            Tuple of (beta, annualised_alpha)

        Why OLS and not library?
        - Formula is simple and auditable: beta = cov/var
        - Adding statsmodels would be overkill for one regression
        """

        strat_excess = strat_returns - self.daily_rf
        mkt_excess = mkt_returns - self.daily_rf

        if len(strat_excess) < 30:  # Not sufficient for a reliable regression
            return 1.0, 0.0

        # OLS : beta = cov(strat,mkt) / var(mkt)
        cov_matrix = np.cov(strat_excess, mkt_excess)
        var_mkt = cov_matrix[1, 1]

        if var_mkt < 1e-10:
            return 1.0, 0.0

        beta = float(cov_matrix[0, 1] / var_mkt)

        alpha_daily = float(strat_excess.mean() - beta * mkt_excess.mean())
        alpha_annual = alpha_daily * self.TRADING_DAYS

        return beta, alpha_annual

    def _rolling_sharpe(self, returns: pd.Series, window: int) -> pd.Series:
        """
        Rolling annualised Sharpe over window of trading days

        Why rolling sharpe?
        - Single sharpe masks inconsistency
        - Rolling sharpe reveals if the strong/weak performance is concentrated
        """

        excess = returns - self.daily_rf
        roll_mean = excess.rolling(window).mean() * self.TRADING_DAYS
        roll_std = returns.rolling(window).std() * np.sqrt(self.TRADING_DAYS)

        return roll_mean / roll_std.replace(0, np.nan)

    def _rolling_alpha(self, strat_returns: pd.Series, mkt_returns: pd.Series, window: int) -> pd.Series:
        """
        Rolling annualised active return (strategy minus benchmark
        """

        active = strat_returns - mkt_returns
        return active.rolling(window).mean() * self.TRADING_DAYS

    # Fix _regime_breakdown signature to accept regimes

    def _regime_breakdown(
        self,
        strat_returns: pd.Series,
        spy_returns: pd.Series,
        strat_nav: pd.Series,
        spy_nav: pd.Series,
        regimes: pd.Series,  # ← now correctly passed in
    ) -> List[RegimeStats]:
        """
        Break performance down by market regime.

        HONEST NOTE: With only 1 year of data, we may have very few bearish
        or volatile regime days. Results should be treated with caution.
        """
        results = []
        for regime_name in ["BULL", "BEAR", "VOLATILE", "SIDEWAYS"]:
            mask = regimes == regime_name
            if mask.sum() < 5:
                print(
                    f"[RegimeAnalysis] ⚠ Only {mask.sum()} days in "
                    f"{regime_name} regime — skipping (too few observations)."
                )
                continue

            sr = strat_returns[mask]
            mr = spy_returns[mask]

            strat_regime_ret = float((1 + sr).prod() - 1) * 100
            mkt_regime_ret = float((1 + mr).prod() - 1) * 100

            strat_sharpe = calculate_sharpe_ratio(sr, risk_free_rate=self.risk_free_rate)
            mkt_sharpe = calculate_sharpe_ratio(mr, risk_free_rate=self.risk_free_rate)

            regime_dates = spy_returns.index[mask]
            strat_mdd = (
                float(calculate_max_drawdown(strat_nav.loc[regime_dates])) * 100 if len(regime_dates) > 1 else 0.0
            )
            spy_mdd = float(calculate_max_drawdown(spy_nav.loc[regime_dates])) * 100 if len(regime_dates) > 1 else 0.0

            results.append(
                RegimeStats(
                    regime_name=regime_name,
                    start_date=(
                        regime_dates[0].to_pydatetime()
                        if hasattr(regime_dates[0], "to_pydatetime")
                        else regime_dates[0]
                    ),
                    end_date=(
                        regime_dates[-1].to_pydatetime()
                        if hasattr(regime_dates[-1], "to_pydatetime")
                        else regime_dates[-1]
                    ),
                    duration_days=int(mask.sum()),
                    strategy_return_pct=strat_regime_ret,
                    benchmark_return_pct=mkt_regime_ret,
                    alpha_pct=strat_regime_ret - mkt_regime_ret,
                    strategy_sharpe=strat_sharpe,
                    benchmark_sharpe=mkt_sharpe,
                    strategy_max_dd=strat_mdd,
                    benchmark_max_dd=spy_mdd,
                    num_trades=0,
                )
            )

        return results
