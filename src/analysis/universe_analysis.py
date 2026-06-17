"""
Universe Selection Analysis Module.

HONEST CONTEXT — WHY THIS MODULE EXISTS:
The original universe (AAPL, GOOGL, MSFT, TSLA, SPY) has significant
selection biases that inflate backtest performance:

1. SURVIVORSHIP BIAS:
   All five assets are current market leaders. Selecting them today and
   backtesting historically ignores companies that existed in the same
   period but subsequently failed or underperformed. Any backtest on
   hand-selected winners will be upward-biased.

2. CONCENTRATION / SECTOR BIAS:
   AAPL, GOOGL, MSFT are all large-cap US technology companies with daily
   return correlations often exceeding 0.7. Adding correlated assets
   provides far less diversification than the count suggests.

3. LIQUIDITY BIAS:
   These are the world's most liquid equities. Real transaction costs,
   bid-ask spreads, and market impact would be minimal. Strategies that
   work here may fail on less liquid assets.

4. MOMENTUM STRATEGY + TECH BULL MARKET BIAS:
   A momentum strategy applied to mega-cap tech in a sustained tech bull
   market is almost guaranteed to produce strong in-sample results.
   This is not alpha — it is correlated beta to a specific sector during
   a specific regime.

Design Philosophy:
- Pure analytical layer — no side effects on portfolio or strategy state
- Documents limitations explicitly rather than hiding them
- Provides actionable suggestions for genuine diversification
"""

from ast import Dict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame


# === DATA CLASSES ===
@dataclass
class UniverseStats:
    """
    Statistical properties of trading universe

    The most important metric is effective_n — the number of statistically
    independent assets. A universe of 5 highly correlated assets may have
    effective_n of only 1.5-2.0, meaning you are not as diversified as
    the asset count implies.

    Reference for effective_n formula: Meucci (2009), "Managing Diversification"
    """

    symbols: List[str]
    correlation_matrix: pd.DataFrame
    avg_pairwise_correlation: float
    effective_n: float  # Eigenvalue-based estimate of independent bets
    sector_concentration: dict[str, float]  # Approximate sector weights
    survivorship_bias_note: str
    momentum_bias_note: str

    def print_report(self) -> None:
        """Print the full universe analysis report."""
        print(f"\n{'=' * 65}")
        print(f"  UNIVERSE SELECTION ANALYSIS")
        print(f"{'=' * 65}")
        print(f"\n  Universe: {', '.join(self.symbols)}")

        print(f"\n  PAIRWISE CORRELATION MATRIX (daily returns):")
        corr = self.correlation_matrix.round(3)
        header = f"  {'':>8}" + "".join(f"{s:>8}" for s in corr.columns)
        print(header)
        for idx, row in corr.iterrows():
            row_str = f"  {idx:>8}" + "".join(f"{v:>8.3f}" for v in row)
            print(row_str)

        print(f"\n  KEY METRICS:")
        print(f"  Average Pairwise Correlation  : " f"{self.avg_pairwise_correlation:.3f}")
        print(f"  Effective N (independent bets): " f"{self.effective_n:.2f} out of {len(self.symbols)}")

        print(f"\n  SECTOR CONCENTRATION (approximate):")
        for sector, weight in self.sector_concentration.items():
            bar = "█" * int(weight / 5)
            print(f"  {sector:<40} {weight:>5.1f}%  {bar}")

        print(f"\n  HONEST LIMITATIONS:")
        print(f"  1. {self.survivorship_bias_note}")
        print(f"  2. {self.momentum_bias_note}")

        print(f"\n  WHAT EFFECTIVE_N = {self.effective_n:.2f} MEANS:")
        if self.effective_n < 2.5:
            print(
                f"  ✗ Your 'five asset' universe provides approximately "
                f"{self.effective_n:.1f} independent bets. This is barely "
                f"better than trading a single asset. The Sharpe ratio benefits "
                f"from appearing diversified while carrying concentrated risk."
            )
        elif self.effective_n < 3.5:
            print(
                f"  ⚠ Moderate concentration. The universe provides some "
                f"diversification but remains heavily exposed to common factors "
                f"(primarily US large-cap technology sector beta)."
            )
        else:
            print(f"  ✓ Reasonable diversification for a 5-asset universe.")

        print(f"{'=' * 65}")


# === UNIVERSE ANALYSER ===


class UniverseAnalyser:
    """
    Analyse the statistical properties of a trading universe.

    Public methods:
        analyse():                  Full universe statistical analysis
        correlation_risk_report():  Identify dangerously correlated pairs
        suggest_diversification():  Propose assets that would genuinely diversify

    Why separate these methods?
    - analyse() produces data (UniverseStats)
    - correlation_risk_report() and suggest_diversification() format for humans
    - Separation of data and display follows the same pattern as PortfolioTracker
      (get_portfolio_summary vs print_portfolio_summary)
    """

    # Approximate sector mappings for the default universe
    # In production, use a proper sector database (e.g., GICS via Bloomberg)
    SECTOR_MAP: Dict[str, Tuple[str, float]] = {
        "AAPL": ("Technology", 0.25),
        "GOOGL": ("Technology", 0.25),
        "MSFT": ("Technology", 0.25),
        "TSLA": ("Consumer Discretionary / Growth", 0.15),
        "SPY": ("Broad Market (30% Tech overlap)", 0.10),
        # Suggested diversifiers — not in original universe
        "GLD": ("Commodities / Inflation Hedge", 0.0),
        "TLT": ("Long-Duration Bonds / Rate Sensitivity", 0.0),
        "XLF": ("Financials", 0.0),
        "XLE": ("Energy", 0.0),
        "IWM": ("Small Cap / Growth", 0.0),
    }

    # Suggested additions to reduce concentration
    DIVERSIFICATION_SUGGESTIONS = [
        {
            "symbol": "GLD",
            "rationale": (
                "Gold ETF — near-zero correlation with tech equities (~0.0 to 0.1). "
                "Acts as portfolio hedge during equity stress. "
                "Reduces tech-sector concentration meaningfully."
            ),
            "expected_correlation_with_tech": 0.05,
        },
        {
            "symbol": "TLT",
            "rationale": (
                "20-year Treasury ETF — negative correlation with equities during "
                "risk-off events (-0.3 to -0.5). Note: this relationship broke down "
                "in 2022 (rate-driven bear market). Be aware of regime dependency."
            ),
            "expected_correlation_with_tech": -0.2,
        },
        {
            "symbol": "XLF",
            "rationale": (
                "Financial sector ETF — lower correlation with tech (~0.5-0.6). "
                "Introduces rate sensitivity and credit cycle exposure. "
                "Genuinely diversifies away from pure tech growth beta."
            ),
            "expected_correlation_with_tech": 0.55,
        },
        {
            "symbol": "IWM",
            "rationale": (
                "Russell 2000 small-cap ETF — tracks different market segment. "
                "Correlation with mega-cap tech ~0.6-0.7. "
                "Adds small-cap risk premium exposure."
            ),
            "expected_correlation_with_tech": 0.65,
        },
    ]

    def analyse(
        self,
        price_data: Dict[str, pd.DataFrame],
        symbols: Optional[List[str]] = None,
    ) -> UniverseStats:
        """
        Compute full universe analysis.

        Args:
            price_data: Symbol -> DataFrame with 'Close' column
                        (standard DataFetcher output format)
            symbols:    Subset of symbols to analyse (default: all in price_data)

        Returns:
            UniverseStats dataclass with all computed metrics

        Why require at least 2 symbols?
        - A correlation matrix requires at least a 2x2 matrix
        - effective_n is undefined for a single-asset universe
        """
        if symbols is None:
            symbols = list(price_data.keys())

        returns_df = self._build_return_matrix(price_data, symbols)

        if returns_df.empty or len(returns_df.columns) < 2:
            raise ValueError(
                "[UniverseAnalyser] Need at least 2 symbols with overlapping dates " "to compute correlation analysis."
            )

        corr_matrix = returns_df.corr()

        # Average pairwise correlation
        n = len(corr_matrix)
        total_corr = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total_corr += corr_matrix.iloc[i, j]
                count += 1

        avg_corr = total_corr / count if count > 0 else 0.0

        eff_n = self._effective_n(corr_matrix)
        sector_conc = self._sector_concentration(symbols)

        return UniverseStats(
            symbols=symbols,
            correlation_matrix=corr_matrix,
            avg_pairwise_correlation=avg_corr,
            effective_n=eff_n,
            sector_concentration=sector_conc,
            survivorship_bias_note=(
                "All assets in this universe are current market leaders selected "
                "AFTER observing their performance. Any company that existed in "
                "this period but subsequently failed (or was delisted) is excluded. "
                "This introduces upward bias in expected returns."
            ),
            momentum_bias_note=(
                "AAPL, GOOGL, MSFT dominated the 2023-2025 bull market. Applying "
                "a momentum strategy to momentum stocks in a momentum regime is "
                "circular — the strategy finds what was already going up. "
                "This does NOT imply the strategy will replicate this performance "
                "in a different market regime or on a different universe."
            ),
        )

    def correlation_risk_report(self, corr_matrix: pd.DataFrame, threshold: float = 0.7) -> None:
        """
         Identify and report dangeorusly correlated pairs

         Correlation of >0.7 indicates that the 2 assets move together closely such that holding both provides minimal
         diversification. The effective position is closer to 1x concentrated rather than 2x diversified

        Args:
             corr_matrix: Output of UniverseStats.correlation_matrix
             threshold:   Correlation above which a pair is flagged (default 0.7)
        """

        print(f"\n  CORRELATION RISK REPORT (threshold: {threshold:.1f}):")
        print(f"  Pairs with r > {threshold:.1f} provide minimal diversification.")
        print(f"  {'-' * 55}")

        found_any = False
        for i in range(len(corr_matrix)):
            for j in range(i + 1, len(corr_matrix)):
                r = corr_matrix.iloc[i, j]
                sym_i = corr_matrix.index[i]
                sym_j = corr_matrix.columns[j]
                if abs(r) > threshold:
                    found_any = True
                    risk_level = "HIGH" if r > 0.85 else "MODERATE"
                    print(f"  {sym_i} ↔ {sym_j}: r = {r:.3f} " f"[{risk_level} CORRELATION RISK]")
                    if risk_level == "HIGH":
                        print(
                            f"    → Holding both offers near-zero diversification. "
                            f"Consider treating as a single position for risk sizing."
                        )

        if not found_any:
            print(f"  No pairs exceed the {threshold:.1f} threshold.")

    def suggest_diversification(self) -> None:
        """
        Print diversification suggestions with rationale.

        Why these four assets?
        - Each represents a genuinely different risk factor
        - Expected correlations with tech are all below 0.7
        - Together they would increase effective_n toward 3-4
        """
        print(f"\n  SUGGESTED UNIVERSE ADDITIONS FOR GENUINE DIVERSIFICATION:")
        print(f"  {'─' * 60}")
        for suggestion in self.DIVERSIFICATION_SUGGESTIONS:
            print(f"\n  + {suggestion['symbol']}:")
            print(f"    Expected correlation with tech: " f"{suggestion['expected_correlation_with_tech']:+.2f}")
            print(f"    Rationale: {suggestion['rationale']}")

        print(f"\n  NOTE: Adding these assets would:")
        print(f"  1. Increase effective_N from ~1.5-2.0 toward 3.0-4.0")
        print(f"  2. Reduce tech-sector beta concentration")
        print(f"  3. Provide more regime-balanced performance")
        print(f"  4. Make the backtest results more representative")
        print(
            f"  5. Likely REDUCE the headline return — but produce a more "
            f"HONEST and REALISTIC performance estimate."
        )

    # === PRIVATE HELPERS ===

    def _build_return_matrix(self, price_data: Dict[str, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
        """
        Build aligned daily return dataframe

        Why dropna()?
        - Different symbols may have different trading calendars
        - Correlation requires aligned, complete rows
        - Dropping unaligned rows is safer than forward-filling prices
        """

        series_dict = {}
        for sym in symbols:
            if sym not in price_data:
                continue
            df = price_data[sym]
            if "Close" not in df.columns:
                continue
            series_dict[sym] = df["Close"].pct_change()

        if not series_dict:
            return pd.DataFrame()

        returns_df = pd.DataFrame(series_dict).dropna()
        return returns_df

    def _effective_n(self, corr_matrix: pd.DataFrame) -> float:
        """
        Estimate effective number of independent bets via eigenvalue method

        Formula: effective_N = (Σ λ_i)² / Σ λ_i²

        Interpretation:
        - Perfectly uncorrelated assets → effective_N = N (full diversification)
        - Perfectly correlated assets   → effective_N = 1 (no diversification)
        - Typical equity portfolios     → effective_N ≈ 0.3N to 0.6N

        Why eigenvalues?
        - Eigenvalues of the correlation matrix capture explained variance
        - Each eigenvalue represents an independent risk dimension
        - A portfolio dominated by one large eigenvalue is concentrated
        - This method is scale-invariant and works for any N
        """

        corr_array = corr_matrix.values.astype(float)
        eigenvalues = np.linalg.eigvalsh(corr_array)

        # Clip small negative eigenvalues (numerical precision noise from linalg)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        eff_n = float((eigenvalues.sum() ** 2) / (eigenvalues**2).sum())
        return eff_n

    def _sector_concentration(self, symbols: list[str]) -> Dict[str, float]:
        """
        Estimate sector exposure based on known SECTOR_MAP mappings

        Why equal-weight per symbol?
        - Strategy uses equal position sizing by default
        - Market-cap weighting would require live data
        - Equal weight is the conservative assumption
        """

        sector_weights: Dict[str, float] = {}
        total = len(symbols)

        for sym in symbols:
            if sym in self.SECTOR_MAP:
                sector, _ = self.SECTOR_MAP[sym]
            else:
                sector = "Unknown"
            sector_weights[sector] = sector_weights.get(sector, 0) + (100.0 / total)

        return dict(sorted(sector_weights.items(), key=lambda x: x[1], reverse=True))
