# Quantitative Trading Research Platform

A Python-based quantitative research platform for developing and evaluating systematic equity trading strategies.

The project originally began as a multi-factor algorithmic trading engine that combined trend, momentum, volume and volatility indicators to generate trading signals across a small universe of liquid U.S. equities.

As development progressed, a more important question emerged:

**How can we determine whether a strategy's historical performance is genuinely robust rather than the result of market exposure, concentration risk or overfitting?**

Version 2 introduces a dedicated research and validation framework designed to answer that question through benchmark attribution, walk-forward validation, diversification diagnostics and drawdown analysis.

The objective is not to maximise historical returns, but to critically evaluate whether those returns are trustworthy.



## Evolution of the Project

### Version 1 — Strategy Development

Version 1 focused on building a systematic trading engine incorporating:

* SMA and EMA trend filters
* RSI and Stochastic momentum indicators
* OBV and VWAP volume analytics
* Bollinger Bands and ATR volatility controls
* Portfolio accounting and transaction cost modelling

The strategy generated positive in-sample performance and served as the foundation for subsequent research.

### Version 2 — Strategy Validation

Version 2 extends the original trading engine with:

* Benchmark Attribution
* Regime Analysis
* Walk-Forward Validation
* Universe Diversification Analysis
* Drawdown Attribution

The focus shifted from signal generation to evaluating whether the observed performance demonstrates evidence of genuine alpha.



## Key Research Findings

Current configuration:

Universe:

* AAPL
* GOOGL
* MSFT
* TSLA
* SPY

### In-Sample Results

* Total Return: +14.88%
* Sharpe Ratio: 0.598
* Maximum Drawdown: -19.21%
* Win Rate: 52.9%

### Benchmark Attribution

* SPY Return: +26.96%
* Excess Return: -12.08%
* Jensen Alpha: -3.61%
* Information Ratio: -0.585

### Walk-Forward Validation

* Out-of-Sample Return: -4.49%
* Out-of-Sample Sharpe: -0.426
* Sharpe Degradation: -171.3%
* Benchmark Outperformance Rate: 33.3%

### Diversification Analysis

* Effective N: 3.23 independent bets out of 5 securities
* Technology Exposure: 60%

### Key Conclusion

Although the strategy generated positive in-sample returns, benchmark attribution and walk-forward testing suggest that the current implementation does not yet provide strong evidence of persistent alpha.

This finding demonstrates the importance of rigorous validation beyond traditional backtesting.



## Research Reports

The platform generates a series of diagnostic reports designed to evaluate strategy robustness beyond traditional return metrics.

Detailed examples can be found in the `/docs/screenshots` directory:

| Report                           | Description                                                                                     |
| -------------------------------- | ----------------------------------------------------------------------------------------------- |
| `benchmark_attribution_report.png` | Performance attribution relative to SPY, including Jensen's Alpha, Beta and Information Ratio   |
| `walk_forward_validation_report.png`       | Out-of-sample validation results and Sharpe degradation analysis                                |
| `universe_diversification_report.png`  | Correlation structure, Effective-N diversification metrics and sector concentration diagnostics |
| `drawdown_attribution_report.png`  | Drawdown lifecycle analysis, recovery periods, Calmar Ratio and Ulcer Index                     |

These reports were introduced in Version 2 to help distinguish genuine strategy robustness from performance driven by market exposure, concentration risk or overfitting.




## Current Limitations

- Small trading universe
- Limited historical dataset
- Concentrated technology exposure
- Evidence of overfitting in walk-forward testing
- Simplified transaction cost assumptions
- No factor attribution framework



## Future Work

Version 3 objectives:

- Expand universe to S&P 500
- Factor attribution analysis
- Parameter sensitivity testing
- Monte Carlo robustness testing
- Portfolio optimization
- Volatility targeting
- Enhanced transaction cost modelling

