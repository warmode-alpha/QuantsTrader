"""Minimal vectorised backtester and performance metrics.

Deliberately simple so every assumption is visible. A fuller version comes in Phase 3.

Conventions
-----------
- `weights` are target portfolio weights decided at the CLOSE of day t, using only
  information available at that close.
- They are held over day t+1, so we shift them by one day before multiplying by returns.
  Skipping this shift is the classic look-ahead bias.
- Costs = turnover x cost_bps. Weight drift between rebalances is ignored (simplification).
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def backtest(weights, rets, cost_bps=5.0):
    """Return a DataFrame with daily gross, net and turnover series."""
    if isinstance(weights, pd.Series):
        weights = weights.to_frame(rets.columns[0] if isinstance(rets, pd.DataFrame) else "asset")
    if isinstance(rets, pd.Series):
        rets = rets.to_frame(weights.columns[0])
    w = weights.reindex(rets.index).ffill().fillna(0.0)[rets.columns.intersection(weights.columns)]
    r = rets[w.columns]
    held = w.shift(1).fillna(0.0)                      # trade at close t, earn day t+1
    gross = (held * r).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    net = gross - turnover * cost_bps / 1e4
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turnover})


def perf_stats(r, name=None):
    """Key performance metrics for a daily simple-return series."""
    r = r.dropna()
    years = len(r) / TRADING_DAYS
    wealth = (1 + r).cumprod()
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    dd = wealth / wealth.cummax() - 1
    return pd.Series({
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "Sortino": r.mean() * TRADING_DAYS / downside if downside > 0 else np.nan,
        "MaxDD": dd.min(),
        "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "t-stat": sharpe * np.sqrt(years),
        "HitRate": (r[r != 0] > 0).mean(),
    }, name=name)


def month_end_dates(index):
    """Last trading day of each month in a DatetimeIndex."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last().values)
