from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from .strategy import StrategyParams, compute_signals

_REQUIRED = ["SMA_short", "SMA_long", "RSI"]


@dataclass(frozen=True)
class ExecutionParams:
    initial_cash: float = 10_000.0
    take_profit_pct: float = 0.05
    stop_loss_pct: float = 0.01
    fee_pct: float = 0.001        # 0.1% of notional, charged on BOTH entry and exit
    slippage_pct: float = 0.0002  # 0.02% adverse price move, on both sides


@dataclass
class Trade:
    side: str   # BUY or SELL
    time: Any
    price: float   # price actually paid/received, after slippage
    qty: float
    fee: float


def _effective_price(price: float, side: str, slippage_pct: float) -> float:
    return price * (1.0 + slippage_pct) if side == "BUY" else price * (1.0 - slippage_pct)


def run_backtest(
    df: pd.DataFrame,
    sp: StrategyParams,
    ep: ExecutionParams,
    signals: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[Trade], List[float]]:
    """
    Long-only, one position at a time, fully invested on entry.

    Timeline for each bar i:
      - signals and exit triggers use information up to the CLOSE of bar i only
      - resulting orders fill at the OPEN of bar i+1, after slippage and fees
      - equity[i] is marked at the close of bar i

    Cash is conserved: a BUY converts cash into position (cost = notional + fee); a SELL converts the
    position back into cash (proceeds = notional - fee). v1 forgot to subtract the purchase notional,
    which double-counted capital while in a position and never charged the entry fee.

    Exits trigger on the CLOSE of bar i (not intrabar high/low) and fill at the next open, so gaps
    through a stop are suffered in full.

    `signals` may be passed in to reuse precomputed indicators (the optimizer does this for speed).
    Returns (data with Equity/Position columns, trades, net per-trade returns).
    """
    data = (signals if signals is not None else compute_signals(df, sp)).dropna(subset=_REQUIRED).copy()
    if len(data) < 2:
        raise ValueError("not enough bars after indicator warm-up to run a backtest")

    close = data["Close"].to_numpy(dtype=float)
    open_ = data["Open"].to_numpy(dtype=float)
    sig = data["entry_signal"].to_numpy(dtype=bool)
    index = data.index
    n = len(data)

    cash = ep.initial_cash
    qty = 0.0
    entry_price: Optional[float] = None
    entry_cost = 0.0                      # cash spent on the open position (notional + entry fee)

    equity = np.empty(n)
    position = np.zeros(n, dtype=bool)
    trades: List[Trade] = []
    trade_returns: List[float] = []

    for i in range(n - 1):
        equity[i] = cash + qty * close[i]
        position[i] = qty > 0.0
        next_open = open_[i + 1]

        # ---- exit (decided on close[i], filled at open[i+1]) ----
        if qty > 0.0 and entry_price is not None:
            ret = (close[i] - entry_price) / entry_price
            if ret >= ep.take_profit_pct or ret <= -ep.stop_loss_pct:
                sell_price = _effective_price(next_open, "SELL", ep.slippage_pct)
                notional = qty * sell_price
                fee = notional * ep.fee_pct
                cash += notional - fee
                trades.append(Trade("SELL", index[i + 1], sell_price, qty, fee))
                trade_returns.append((notional - fee) / entry_cost - 1.0)    # net of both fees
                qty, entry_price, entry_cost = 0.0, None, 0.0

        # ---- entry (decided on close[i], filled at open[i+1]) ----
        if qty == 0.0 and sig[i] and cash > 0.0:
            buy_price = _effective_price(next_open, "BUY", ep.slippage_pct)
            qty = cash / (buy_price * (1.0 + ep.fee_pct))     # spend all cash, fee included
            notional = qty * buy_price
            fee = notional * ep.fee_pct
            cash -= notional + fee                            # <- the line v1 got wrong
            entry_price, entry_cost = buy_price, notional + fee
            trades.append(Trade("BUY", index[i + 1], buy_price, qty, fee))

    equity[n - 1] = cash + qty * close[n - 1]
    position[n - 1] = qty > 0.0
    data["Equity"] = equity
    data["Position"] = position
    return data, trades, trade_returns
