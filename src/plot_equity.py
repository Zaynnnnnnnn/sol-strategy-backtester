import matplotlib.pyplot as plt

from .data import fetch_ohlc, load_ohlc_csv
from .strategy import StrategyParams
from .backtest import ExecutionParams, run_backtest


def plot_equity_curve(symbol="SOL-USD", period="6mo", interval="1h", csv=None, out="equity_curve.png"):
    df = load_ohlc_csv(csv) if csv else fetch_ohlc(symbol, period, interval)

    sp = StrategyParams()
    ep = ExecutionParams()

    equity_df, trades, trade_returns = run_backtest(df, sp, ep)

    plt.figure(figsize=(10, 6))
    plt.plot(equity_df.index, equity_df["Equity"])
    plt.title(f"Equity Curve — {symbol}")
    plt.xlabel("Time")
    plt.ylabel("Portfolio Value ($)")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.show()

    print(f"Saved {out}")


if __name__ == "__main__":
    plot_equity_curve()
