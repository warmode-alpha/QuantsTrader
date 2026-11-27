# QuantsTrader

Learning-first quantitative trading research. See [ROADMAP.md](ROADMAP.md).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

`src/data.py` downloads prices via yfinance (cached in `data/`). If the download fails it
falls back to simulated prices and prints a warning.
