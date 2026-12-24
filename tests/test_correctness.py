"""Correctness tests. The first group reproduces bugs found in review (they failed on v1)."""
import numpy as np
import pandas as pd
import pytest

from src.backtest import ExecutionParams, run_backtest
from src.indicators import rsi
from src.metrics import max_drawdown_pct
from src.strategy import StrategyParams, compute_signals


def synth(seed=1, n=3000, vol=0.008, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = np.r_[close[0], close[:-1]]
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.002,
                         "Low": np.minimum(open_, close) * 0.998, "Close": close, "Volume": 1.0}, index=idx)


def ledger_equity(eq_df, trades, cash0):
    """Independent equity curve rebuilt ONLY from the trade log: cash moves with every fill."""
    cash, pos, k, out = cash0, 0.0, 0, []
    tr = sorted(trades, key=lambda t: t.time)
    for ts, close in zip(eq_df.index, eq_df["Close"]):
        while k < len(tr) and tr[k].time <= ts:
            t = tr[k]
            if t.side == "BUY":
                cash -= t.qty * t.price + t.fee
                pos = t.qty
            else:
                cash += t.qty * t.price - t.fee
                pos = 0.0
            k += 1
        out.append(cash + pos * close)
    return pd.Series(out, index=eq_df.index)


@pytest.mark.parametrize("seed", range(1, 8))
def test_equity_curve_matches_independent_ledger(seed):
    """v1 bug: entry never deducted the purchase cost, so equity double-counted capital (peaking ~2x
    initial cash) and entry fees were never charged."""
    ep = ExecutionParams()                                  # real fees + slippage
    eq, trades, _ = run_backtest(synth(seed), StrategyParams(), ep)
    ref = ledger_equity(eq, trades, ep.initial_cash)
    assert len(trades) > 4
    np.testing.assert_allclose(eq["Equity"].to_numpy(), ref.to_numpy(), rtol=1e-9)
    assert max_drawdown_pct(eq["Equity"]) == pytest.approx(max_drawdown_pct(ref))


def test_equity_cannot_exceed_what_prices_allow():
    """A path that moves <6% in total can never put equity near 2x capital."""
    n = 600
    close = 100 * (1 + 0.0001) ** np.arange(n)
    df = pd.DataFrame({"Open": np.r_[close[0], close[:-1]], "High": close, "Low": close,
                       "Close": close, "Volume": 1.0}, index=pd.date_range("2024-01-01", periods=n, freq="h"))
    ep = ExecutionParams(fee_pct=0.0, slippage_pct=0.0, take_profit_pct=10.0, stop_loss_pct=10.0)
    eq, trades, _ = run_backtest(df, StrategyParams(short_window=5, long_window=20, rsi_threshold=50.0), ep)
    assert len(trades) >= 1
    assert eq["Equity"].max() < ep.initial_cash * 1.07


def test_fees_reduce_final_value():
    df = synth(3)
    free = run_backtest(df, StrategyParams(), ExecutionParams(fee_pct=0.0, slippage_pct=0.0))[0]["Equity"].iloc[-1]
    costly = run_backtest(df, StrategyParams(), ExecutionParams(fee_pct=0.002, slippage_pct=0.0005))[0]["Equity"].iloc[-1]
    assert costly < free


def test_rsi_all_gains_is_100_not_nan():
    """v1 bug: avg_loss == 0 gave NaN, and dropna() then deleted exactly the strongest-uptrend bars."""
    out = rsi(pd.Series(np.arange(1, 40, dtype=float)), 14)
    assert out.iloc[-1] == 100.0
    assert out.iloc[14:].notna().all()


def test_trade_returns_are_net_of_both_fees():
    df = synth(2)
    ep = ExecutionParams(fee_pct=0.01, slippage_pct=0.0)    # 1% per side, exaggerated on purpose
    eq, trades, rets = run_backtest(df, StrategyParams(), ep)
    buys = [t for t in trades if t.side == "BUY"]
    sells = [t for t in trades if t.side == "SELL"]
    for b, s, r in zip(buys, sells, rets):
        expected = (s.qty * s.price - s.fee) / (b.qty * b.price + b.fee) - 1.0
        assert r == pytest.approx(expected)


# ---- look-ahead: the property the README claims -------------------------------------------------
def test_signal_at_t_depends_only_on_data_up_to_t():
    """Truncation test: recompute signals on data cut at t; the decision at t must be identical.
    If any indicator peeked at the future, these would differ."""
    df = synth(5, n=500)
    sp = StrategyParams(short_window=5, long_window=20, rsi_threshold=50.0)
    full = compute_signals(df, sp)["entry_signal"]
    for t in range(60, 500, 7):
        cut = compute_signals(df.iloc[: t + 1], sp)["entry_signal"]
        assert bool(cut.iloc[-1]) == bool(full.iloc[t]), f"decision at bar {t} changed when future was removed"


def test_trades_execute_on_the_bar_after_the_signal_at_that_bars_open():
    df = synth(6)
    sp, ep = StrategyParams(), ExecutionParams()
    eq, trades, _ = run_backtest(df, sp, ep)
    sig = compute_signals(df, sp)["entry_signal"]
    for t in trades:
        if t.side == "BUY":
            j = df.index.get_loc(t.time)
            assert bool(sig.iloc[j - 1]), "BUY without a signal on the previous bar"
            assert t.price == pytest.approx(df["Open"].iloc[j] * (1 + ep.slippage_pct))
