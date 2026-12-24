# SOL strategy backtester

A small backtester for a long-only SMA crossover + RSI strategy, run on SOL-USD hourly bars. I wrote it to find out whether a simple rule has any edge, or whether I was just picking the best of many tries.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q

python -m src.cli --symbol SOL-USD --save-data data/sol_1h.csv   # download once and save the data
python -m src.cli --csv data/sol_1h.csv                          # one backtest from the saved file
python -m src.cli --csv data/sol_1h.csv --optimize               # grid search, hold-out and null benchmark
```

yfinance returns a different window every day, so always rerun from the saved CSV when you quote numbers.

## How it trades

- A signal uses data up to the close of bar t. The order fills at the open of bar t+1.
- Fees are 0.1% per side and slippage is 0.02%, both configurable.
- Stop loss and take profit are checked on the close, not on intrabar highs and lows. The exit fills at the next open, so a gap through a stop costs the full gap.
- Long only, fully invested, one position at a time.

## What the optimizer prints

`--optimize` does not just show the best row of the grid. It prints three things:

1. The best of 162 configs on the data they were tuned on. This is optimistic by construction.
2. A hold-out check: tune on the first 60% of the bars, then judge on the rest. It also prints the rank correlation between in-sample and out-of-sample Sharpe across all configs. Near zero means the in-sample ranking told you nothing.
3. A null benchmark: the same 162-config search on shuffled-return data, which has no structure to find. The p-value is how often the best config on shuffled data looks as good as the real one.

On synthetic data with no edge, the in-sample Sharpe of 3.40 fell to -1.41 out of sample, the rank correlation was +0.02 and the null-benchmark p-value was 0.71. On data with a planted trend, the null benchmark flagged the edge in 6 of 6 seeds. On pure noise it raised a false alarm in 1 of 6, which is about what a 5% test gives.

## Tests

`python -m pytest -q` runs 21 tests. The ones I care most about:

- **Ledger test:** the equity curve has to match one rebuilt only from the trade log.
- **Look-ahead test:** cut the data at bar t and recompute. The signal at t must not change.
- **Execution test:** every buy follows a signal on the previous bar and fills at the next open.
- **Validator test:** the null benchmark runs on a planted-trend dataset (must detect) and on noise (must not).

## Results on real data

Not filled in yet. I will add them after running the commands above, with the date range and the CSV.

## Bugs fixed from the first version

- On entry the engine never took the purchase cost out of cash, so equity counted the same money twice and peaked near 2x the starting capital. Entry fees were never charged either.
- RSI returned NaN when a window had no losses, and `dropna()` then removed exactly the strongest uptrend bars. It now returns 100 for that case and 50 for a flat window.
- The first README quoted a 13.84% return, Sharpe 3.38 and -56% max drawdown. Those came from the accounting bug and from reporting the best of 162 tuned configs, so please do not quote them.

## Limitations

One asset, one price history, long only, exits on closes only, constant slippage, no market impact, no funding costs. The null benchmark shuffles returns, which also removes volatility clustering. A low p-value is a reason to look closer, not proof of an edge. RSI uses simple averages (Cutler's version), not Wilder's smoothing.
