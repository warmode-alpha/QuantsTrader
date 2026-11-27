"""Price data loading with a local cache and a simulated fallback."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def simulate_prices(tickers, start="2010-01-01", end=None, seed=42):
    """Simulated daily prices: a random walk with fat-tailed (Student-t) shocks.

    Used only when real data cannot be downloaded. Fat tails are included on
    purpose so the statistics behave roughly like real markets.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end or pd.Timestamp.today())
    out = {}
    for t in tickers:
        mu, sigma, df = 0.07 / 252, 0.18 / np.sqrt(252), 4
        shocks = rng.standard_t(df, len(idx)) * np.sqrt((df - 2) / df)
        out[t] = 100 * np.exp(np.cumsum(mu - 0.5 * sigma**2 + sigma * shocks))
    return pd.DataFrame(out, index=idx)


def load_prices(tickers, start="2010-01-01", end=None):
    """Adjusted close prices, one column per ticker.

    Order: local CSV cache -> yfinance download -> simulated fallback.
    """
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{'_'.join(tickers)}_{start}_{end or 'latest'}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    try:
        import logging

        import yfinance as yf

        logging.getLogger("yfinance").setLevel(logging.CRITICAL)

        px = yf.download(tickers, start=start, end=end, auto_adjust=True,
                         progress=False)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame(tickers[0])
        px = px.dropna(how="all")
        if px.empty:
            raise ValueError("empty download")
        px.to_csv(cache)
        return px
    except Exception as e:  # network blocked, ticker missing, etc.
        print(f"[data] Download failed ({type(e).__name__}); using SIMULATED prices.")
        return simulate_prices(tickers, start, end)
