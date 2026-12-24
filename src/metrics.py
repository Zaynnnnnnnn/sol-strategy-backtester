from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Performance:
    final_value: float
    profit: float
    return_pct: float
    trades: int
    win_rate_pct: float
    avg_trade_return_pct: float
    max_drawdown_pct: float
    profit_factor: float
    sharpe: float
    buy_hold_return_pct: float   # context: what simply holding the asset over the same bars returned
    exposure_pct: float          # share of bars with an open position
    open_at_end: bool            # True if the final equity includes an unrealised position


# Bars per year for a 24/7 market (crypto). Pass the right value for other markets.
PERIODS_PER_YEAR = {"1m": 525_600, "5m": 105_120, "15m": 35_040, "30m": 17_520,
                    "1h": 8_760, "1d": 365, "1wk": 52}


def max_drawdown_pct(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    return float(dd.min() * 100.0)  # negative


def profit_factor(trade_returns: List[float]) -> float:
    gains = sum(r for r in trade_returns if r > 0)
    losses = -sum(r for r in trade_returns if r < 0)
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def sharpe_ratio(returns: pd.Series, annualization: float = 8760.0) -> float:
    """Annualised Sharpe of per-bar returns (risk-free rate taken as 0). `annualization` = bars per year."""
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    mu = r.mean()
    sigma = r.std(ddof=1)
    if sigma == 0 or np.isnan(sigma):
        return 0.0
    return float((mu / sigma) * np.sqrt(annualization))


def summarize(
    equity_df: pd.DataFrame,
    trade_returns: List[float],
    initial_cash: float,
    periods_per_year: float = 8760.0,
) -> Performance:
    final_value = float(equity_df["Equity"].iloc[-1])
    profit = final_value - initial_cash
    return_pct = (profit / initial_cash) * 100.0

    trades = len(trade_returns)
    wins = sum(1 for r in trade_returns if r > 0)
    win_rate = (wins / trades) * 100.0 if trades else 0.0
    avg_trade = (sum(trade_returns) / trades) * 100.0 if trades else 0.0

    mdd = max_drawdown_pct(equity_df["Equity"])
    pf = profit_factor(trade_returns)

    returns = equity_df["Equity"].pct_change()
    sharpe = sharpe_ratio(returns, periods_per_year)

    return Performance(
        final_value=final_value,
        profit=profit,
        return_pct=return_pct,
        trades=trades,
        win_rate_pct=win_rate,
        avg_trade_return_pct=avg_trade,
        max_drawdown_pct=mdd,
        profit_factor=pf,
        sharpe=sharpe,
        buy_hold_return_pct=float((equity_df["Close"].iloc[-1] / equity_df["Close"].iloc[0] - 1.0) * 100.0),
        exposure_pct=float(equity_df["Position"].mean() * 100.0) if "Position" in equity_df else float("nan"),
        open_at_end=bool(equity_df["Position"].iloc[-1]) if "Position" in equity_df else False,
    )
