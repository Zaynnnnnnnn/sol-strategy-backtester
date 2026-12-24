"""
Parameter search with the guard-rails a bare grid search lacks.

A grid search reports the BEST of N configurations on the same data it was tuned on. The best of
N noisy outcomes is biased upward even when no strategy has any edge, so three tools are provided:

  grid_search      the sweep itself (in-sample; treat the top row as optimistic)
  holdout_study    choose on the first part of the data, judge on the later part the choice never saw
  null_benchmark   run the SAME sweep on shuffled-return data with no exploitable structure and ask
                   how often the best-of-N looks as good as the real one
"""
from itertools import product
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd

from .backtest import ExecutionParams, run_backtest
from .metrics import summarize
from .strategy import StrategyParams, compute_signals

GRID = {
    "short": [5, 10, 15],
    "long": [30, 40, 60],
    "rsi_thr": [55.0, 60.0, 67.0],
    "tp": [0.03, 0.05, 0.10],
    "sl": [0.01, 0.02],
}


def _configs() -> Iterator[Tuple[StrategyParams, ExecutionParams, Dict[str, float]]]:
    for sw, lw, rsi_t, tp, sl in product(GRID["short"], GRID["long"], GRID["rsi_thr"], GRID["tp"], GRID["sl"]):
        if sw >= lw:
            continue
        yield (StrategyParams(short_window=sw, long_window=lw, rsi_threshold=rsi_t),
               ExecutionParams(take_profit_pct=tp, stop_loss_pct=sl),
               {"short": sw, "long": lw, "rsi_thr": rsi_t, "tp": tp, "sl": sl})


def n_configs() -> int:
    return sum(1 for _ in _configs())


def grid_search(df: pd.DataFrame, periods_per_year: float = 8760.0) -> pd.DataFrame:
    """IN-SAMPLE sweep, sorted by Sharpe. Indicators are computed once per signal setting and reused."""
    cache: Dict[StrategyParams, pd.DataFrame] = {}
    rows: List[dict] = []
    for sp, ep, key in _configs():
        if sp not in cache:
            cache[sp] = compute_signals(df, sp)
        eq, _, rets = run_backtest(df, sp, ep, signals=cache[sp])
        perf = summarize(eq, rets, ep.initial_cash, periods_per_year)
        rows.append({**key, "return_pct": perf.return_pct, "max_dd_pct": perf.max_drawdown_pct,
                     "trades": perf.trades, "win_rate_pct": perf.win_rate_pct, "sharpe": perf.sharpe})
    out = pd.DataFrame(rows)
    return out.sort_values("sharpe", ascending=False).reset_index(drop=True) if len(out) else out


def holdout_study(df: pd.DataFrame, train_frac: float = 0.6, periods_per_year: float = 8760.0) -> dict:
    """
    Tune on the first `train_frac` of the bars, then evaluate EVERY config on the later bars.
    Returns the full table, the chosen config's out-of-sample result, and the rank correlation between
    in-sample and out-of-sample Sharpe across configs: near 0 means in-sample ranking told us nothing.
    Note: each segment re-warms its own indicators, so the first ~long_window bars of the test
    segment cannot trade.
    """
    split = int(len(df) * train_frac)
    train, test = df.iloc[:split], df.iloc[split:]
    ins = grid_search(train, periods_per_year)
    oos = grid_search(test, periods_per_year)
    keys = ["short", "long", "rsi_thr", "tp", "sl"]
    merged = ins.merge(oos, on=keys, suffixes=("_is", "_oos"))
    chosen = merged.iloc[0]                                    # best in-sample Sharpe
    corr = merged["sharpe_is"].rank().corr(merged["sharpe_oos"].rank())
    return {
        "table": merged,
        "chosen": chosen,
        "rank_corr_is_oos": float(corr),
        "n_train": len(train),
        "n_test": len(test),
        "n_configs": len(merged),
    }


def shuffled_returns_path(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Same bar-return distribution as `df`, but order destroyed: no trend, autocorrelation or regime
    structure remains for a strategy to exploit. (It also destroys volatility clustering.)"""
    close = df["Close"].to_numpy(dtype=float)
    log_r = np.diff(np.log(close))
    new_close = close[0] * np.exp(np.r_[0.0, np.cumsum(rng.permutation(log_r))])
    new_open = np.r_[new_close[0], new_close[:-1]]
    return pd.DataFrame({"Open": new_open,
                         "High": np.maximum(new_open, new_close),
                         "Low": np.minimum(new_open, new_close),
                         "Close": new_close, "Volume": 1.0}, index=df.index)


def null_benchmark(df: pd.DataFrame, n_paths: int = 30, seed: int = 0, periods_per_year: float = 8760.0) -> dict:
    """
    Run the whole grid on `n_paths` shuffled-return datasets and compare the best Sharpe found on the
    real data with the best Sharpe found on each null dataset.
    p_value = P(best-of-grid Sharpe on structureless data >= best on real data), with the +1 correction.
    A small p means the real best is hard to explain as best-of-N luck on this price distribution.
    """
    rng = np.random.default_rng(seed)
    real_best = float(grid_search(df, periods_per_year)["sharpe"].iloc[0])
    null_best = np.array([float(grid_search(shuffled_returns_path(df, rng), periods_per_year)["sharpe"].iloc[0])
                          for _ in range(n_paths)])
    return {
        "real_best_sharpe": real_best,
        "null_best_sharpe": null_best,
        "null_median": float(np.median(null_best)),
        "null_p95": float(np.percentile(null_best, 95)),
        "p_value": float((1 + np.sum(null_best >= real_best)) / (n_paths + 1)),
        "n_paths": n_paths,
        "n_configs": n_configs(),
    }
