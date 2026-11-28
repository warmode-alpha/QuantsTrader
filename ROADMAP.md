# QuantsTrader Roadmap

Goal: understand the statistics and logic behind trading strategies, then build our own.
Every strategy = **a hypothesis about why prices are not random** + proof it is
(a) statistically real, (b) profitable after costs, (c) not overfit to the past.

| Phase | Topic | Key concepts | Deliverable |
|---|---|---|---|
| 0 | Foundations | Simple vs log returns, compounding, volatility, drawdown, fat tails, market mechanics (spread, slippage, fees) | `notebooks/01_returns_and_volatility.ipynb` |
| 1 | Statistics for markets | Hypothesis tests, t-stats, OLS (alpha/beta), stationarity (ADF), autocorrelation | `notebooks/02_stats_toolkit.ipynb` |
| 2 | Strategy archetypes | Momentum, mean reversion (z-score, OU process), pairs/cointegration, factors, volatility (GARCH) | `notebooks/03_momentum.ipynb`, `04_mean_reversion.ipynb`, then `05`–`06` |
| 3 | Backtesting correctly | Look-ahead & survivorship bias, walk-forward, costs, Sharpe/Sortino/drawdown, Deflated Sharpe | Our own backtester in `src/` |
| 4 | Risk & portfolio | Vol targeting, Kelly, diversification, mean-variance, VaR/CVaR | Portfolio module |
| 5 | Our strategy | Hypothesis -> signal -> backtest -> robustness -> paper trade | Strategy + report |

## Tools to study
- Data: `yfinance`, `ccxt` (crypto)
- Stats: `statsmodels`, `arch`, `scipy`
- Backtesting: `vectorbt`, `backtrader`, `zipline-reloaded`
- Analytics: `quantstats`, `pyfolio-reloaded`
- Portfolio: `PyPortfolioOpt`, `Riskfolio-Lib`
- Platforms: `QuantConnect/Lean`, `microsoft/qlib`, `freqtrade`

## Reading (in order)
1. Ernest Chan, *Quantitative Trading*
2. Ernest Chan, *Algorithmic Trading*
3. Marcos Lopez de Prado, *Advances in Financial Machine Learning*
4. Grinold & Kahn, *Active Portfolio Management*

## Decisions
- Asset class: **US equities** (ETFs + large caps).
