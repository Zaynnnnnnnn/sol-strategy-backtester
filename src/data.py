from pathlib import Path
from typing import Optional

import pandas as pd

_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):          # newer yfinance returns (field, ticker) columns
        df.columns = df.columns.get_level_values(0)
    keep = [c for c in _COLS if c in df.columns]
    df = df[keep].dropna()
    if "Open" not in df.columns or "Close" not in df.columns:
        raise ValueError("Expected OHLC columns not found.")
    return df


def fetch_ohlc(symbol: str, period: str, interval: str, save_to: Optional[str] = None) -> pd.DataFrame:
    """
    Download OHLCV with yfinance. A rolling window like '6mo' returns different data every day, so
    results are NOT reproducible unless you save the data (save_to=...) and rerun from the file.
    """
    import yfinance as yf   # imported lazily so the rest of the package (and tests) work without it

    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise ValueError(f"No data returned for {symbol} period={period} interval={interval}")
    df = _clean(df)
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_to)
    return df


def load_ohlc_csv(path: str) -> pd.DataFrame:
    """Load a previously saved OHLCV file (index = timestamps). Use this for reproducible runs."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return _clean(df)
