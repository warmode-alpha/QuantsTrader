"""Mean-reversion helpers: OU simulation, half-life, hedge ratios, z-score position rules."""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def simulate_ou(n, theta, mu=0.0, sigma=1.0, x0=None, seed=0):
    """Discrete Ornstein-Uhlenbeck process: x_t = x_{t-1} + theta*(mu - x_{t-1}) + sigma*eps."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = mu if x0 is None else x0
    for t in range(1, n):
        x[t] = x[t - 1] + theta * (mu - x[t - 1]) + sigma * rng.standard_normal()
    return x


def half_life(series):
    """Mean-reversion half-life (in periods) from the regression dX_t = a + lam * X_{t-1} + e.

    half-life = -ln(2) / ln(1 + lam). Returns inf if the series does not mean-revert (lam >= 0).
    """
    s = pd.Series(series).dropna()
    lag, delta = s.shift(1).iloc[1:], s.diff().iloc[1:]
    lam = sm.OLS(delta, sm.add_constant(lag)).fit().params.iloc[1]
    return np.inf if lam >= 0 else -np.log(2) / np.log(1 + lam)


def hedge_ratio(y, x):
    """OLS of y on x (with intercept). Returns (alpha, beta)."""
    m = sm.OLS(y, sm.add_constant(x)).fit()
    return m.params.iloc[0], m.params.iloc[1]


def zscore_positions(z, entry=2.0, exit=0.5, stop=None, long_only=False):
    """State-machine position from a z-score series.

    - Flat -> long (+1) when z < -entry; flat -> short (-1) when z > +entry (unless long_only).
    - Long exits when z > -exit; short exits when z < +exit.
    - Optional stop-loss: exit if |z| > stop, then stay flat until |z| falls back below entry.
    """
    pos = np.zeros(len(z))
    cur, stopped = 0, False
    for i, v in enumerate(np.asarray(z, dtype=float)):
        if np.isnan(v):
            cur = 0
        else:
            if stopped and abs(v) < entry:
                stopped = False
            if cur == 0 and not stopped:
                if v < -entry:
                    cur = 1
                elif v > entry and not long_only:
                    cur = -1
            elif cur == 1 and (v > -exit or (stop and v < -stop)):
                stopped = bool(stop and v < -stop)
                cur = 0
            elif cur == -1 and (v < exit or (stop and v > stop)):
                stopped = bool(stop and v > stop)
                cur = 0
        pos[i] = cur
    return pd.Series(pos, index=getattr(z, "index", None))


def pair_weights(position, beta, y_name, x_name):
    """Portfolio weights for a spread position: +1 = long y, short beta*x. Gross exposure = 1."""
    scale = 1.0 + abs(beta)
    return pd.DataFrame({y_name: position / scale, x_name: -beta * position / scale})
