import argparse

from .backtest import ExecutionParams, run_backtest
from .data import fetch_ohlc, load_ohlc_csv
from .metrics import PERIODS_PER_YEAR, summarize
from .optimizer import grid_search, holdout_study, n_configs, null_benchmark
from .strategy import StrategyParams


def _print_perf(perf, trades_n: int) -> None:
    print(f"Final Value:  ${perf.final_value:,.2f}   (buy & hold over same bars: {perf.buy_hold_return_pct:+.2f}%)")
    print(f"Return:       {perf.return_pct:.2f}%   Profit: ${perf.profit:,.2f}")
    print(f"Trades:       {perf.trades}   Win rate: {perf.win_rate_pct:.1f}%   Avg trade (net): {perf.avg_trade_return_pct:.2f}%")
    print(f"Max DD:       {perf.max_drawdown_pct:.2f}%   Exposure: {perf.exposure_pct:.0f}% of bars")
    print(f"Profit factor {perf.profit_factor:.2f}   Sharpe: {perf.sharpe:.2f}")
    if perf.open_at_end:
        print("Note: a position was still open at the end; final value includes it at the last close.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="SOL-USD")
    p.add_argument("--period", default="6mo")
    p.add_argument("--interval", default="1h")
    p.add_argument("--csv", help="Load OHLCV from this CSV instead of downloading (reproducible runs)")
    p.add_argument("--save-data", help="Save the downloaded OHLCV to this CSV so the run can be reproduced")

    p.add_argument("--short", type=int, default=10)
    p.add_argument("--long", type=int, default=40)
    p.add_argument("--rsi_threshold", type=float, default=67.0)
    p.add_argument("--tp", type=float, default=0.05)
    p.add_argument("--sl", type=float, default=0.01)
    p.add_argument("--fee", type=float, default=0.001)
    p.add_argument("--slippage", type=float, default=0.0002)
    p.add_argument("--cash", type=float, default=10_000.0)

    p.add_argument("--optimize", action="store_true",
                   help="Grid search WITH hold-out evaluation and a null benchmark")
    p.add_argument("--null-paths", type=int, default=50, help="Shuffled-return datasets for the null benchmark")
    args = p.parse_args()

    df = load_ohlc_csv(args.csv) if args.csv else fetch_ohlc(args.symbol, args.period, args.interval, args.save_data)
    ppy = PERIODS_PER_YEAR.get(args.interval, 8760)
    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    if args.optimize:
        N = n_configs()
        full = grid_search(df, ppy)
        print(f"\n[1] IN-SAMPLE grid search ({N} configs). Optimistic: this is the best of {N} on the data it was tuned on.")
        print(full.head(5).to_string(index=False))

        h = holdout_study(df, 0.6, ppy)
        c = h["chosen"]
        print(f"\n[2] HOLD-OUT: tuned on first {h['n_train']} bars, judged on the last {h['n_test']} (never seen)")
        print(f"    chosen config: short={int(c.short)} long={int(c.long)} rsi>{c.rsi_thr} tp={c.tp} sl={c.sl}")
        print(f"    in-sample Sharpe {c.sharpe_is:.2f}  ->  out-of-sample Sharpe {c.sharpe_oos:.2f} "
              f"(return {c.return_pct_oos:+.1f}%, {int(c.trades_oos)} trades)")
        print(f"    rank correlation of in-sample vs out-of-sample Sharpe across all configs: {h['rank_corr_is_oos']:+.2f} "
              f"(near 0 = in-sample ranking was uninformative)")

        nb = null_benchmark(df, n_paths=args.null_paths, seed=0, periods_per_year=ppy)
        print(f"\n[3] NULL BENCHMARK: same {nb['n_configs']}-config sweep on {nb['n_paths']} shuffled-return datasets")
        print(f"    best Sharpe on real data: {nb['real_best_sharpe']:.2f} | best on shuffled data: "
              f"median {nb['null_median']:.2f}, 95th pct {nb['null_p95']:.2f}")
        print(f"    p-value = {nb['p_value']:.3f}  (chance that best-of-{nb['n_configs']} on structureless data looks this good)")
        print("    Caveats: one asset, one window, shuffling also removes volatility clustering. "
              "A low p-value is a reason to look closer, not proof of an edge.")
        return

    sp = StrategyParams(short_window=args.short, long_window=args.long, rsi_threshold=args.rsi_threshold)
    ep = ExecutionParams(initial_cash=args.cash, take_profit_pct=args.tp, stop_loss_pct=args.sl,
                         fee_pct=args.fee, slippage_pct=args.slippage)
    equity_df, trades, trade_returns = run_backtest(df, sp, ep)
    perf = summarize(equity_df, trade_returns, ep.initial_cash, ppy)
    print("\nBacktest Summary")
    print(f"Symbol: {args.symbol} | period={args.period} interval={args.interval}")
    print("Parameters were NOT tuned in this run." if (args.short, args.long, args.rsi_threshold, args.tp, args.sl) == (10, 40, 67.0, 0.05, 0.01)
          else "Custom parameters.")
    _print_perf(perf, len(trades))


if __name__ == "__main__":
    main()
