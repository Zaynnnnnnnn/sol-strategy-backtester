import numpy as np
import pandas as pd
import pytest

from src.optimizer import grid_search, holdout_study, n_configs, null_benchmark, shuffled_returns_path
from tests.test_correctness import synth


def regime_data(seed, n=4320, persist=0.995, drift=0.0015, vol=0.004):
    """Planted edge: persistent up/down trending regimes, which a trend follower should exploit."""
    rng = np.random.default_rng(seed)
    state, r = 1, np.empty(n)
    for i in range(n):
        if rng.random() > persist:
            state = -state
        r[i] = state * drift + rng.normal(0, vol)
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close), "Low": np.minimum(open_, close),
                         "Close": close, "Volume": 1.0}, index=pd.date_range("2024-01-01", periods=n, freq="h"))


def test_grid_has_expected_size_and_columns():
    g = grid_search(synth(1, 1500))
    assert len(g) == n_configs() == 162
    assert {"sharpe", "return_pct", "max_dd_pct", "trades"} <= set(g.columns)
    assert g["sharpe"].is_monotonic_decreasing


def test_holdout_uses_unseen_later_data():
    h = holdout_study(synth(2, 3000), train_frac=0.6)
    assert h["n_train"] == 1800 and h["n_test"] == 1200
    assert h["n_configs"] == 162 and -1.0 <= h["rank_corr_is_oos"] <= 1.0


def test_shuffled_path_keeps_return_distribution_but_destroys_order():
    df = synth(3, 2000)
    sh = shuffled_returns_path(df, np.random.default_rng(0))
    r0, r1 = np.diff(np.log(df["Close"])), np.diff(np.log(sh["Close"]))
    assert np.allclose(np.sort(r0), np.sort(r1))        # same multiset of returns
    assert not np.allclose(r0, r1)                       # different order
    assert sh["Close"].iloc[-1] == pytest.approx(df["Close"].iloc[-1])   # same total return


def test_null_benchmark_is_deterministic():
    df = synth(4, 1500)
    a, b = null_benchmark(df, n_paths=3, seed=1), null_benchmark(df, n_paths=3, seed=1)
    assert a["p_value"] == b["p_value"] and (a["null_best_sharpe"] == b["null_best_sharpe"]).all()


def test_null_benchmark_detects_planted_edge_but_not_noise():
    """Ground-truth check of the validator itself (10 paths => smallest possible p = 1/11 = 0.091)."""
    planted = null_benchmark(regime_data(4), n_paths=10, seed=4)
    noise = null_benchmark(synth(1, 4320), n_paths=10, seed=1)
    assert planted["p_value"] <= 0.10
    assert noise["p_value"] > 0.20
