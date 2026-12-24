import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    if window <= 0:
        raise ValueError("window must be > 0")
    return series.rolling(window=window, min_periods=window).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """
    RSI using simple moving averages of gains and losses (Cutler's variant, not Wilder's smoothing).

    Edge cases are defined, not NaN:
      - no losses in the window (pure uptrend)  -> 100
      - no gains and no losses (flat)           -> 50
    v1 returned NaN for a pure uptrend, and the later dropna() silently deleted those bars.
    """
    if window <= 0:
        raise ValueError("window must be > 0")

    delta = close.diff()
    avg_gain = delta.clip(lower=0.0).where(delta.notna()).rolling(window, min_periods=window).mean()
    avg_loss = (-delta).clip(lower=0.0).where(delta.notna()).rolling(window, min_periods=window).mean()

    with_losses = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss.where(avg_loss > 0))
    out = with_losses.where(avg_loss > 0, 100.0)                  # no losses -> 100
    out = out.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)   # flat -> 50
    return out.where(avg_gain.notna() & avg_loss.notna())         # keep the warm-up as NaN
