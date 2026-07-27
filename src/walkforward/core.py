import itertools

import numpy as np
import pandas as pd
from purgedcv import WalkForwardSplit

from config import COST_BPS
from backtest.engine import backtest_signal_matrix
from backtest.metrics import sharpe_ratio


def expand_param_grid(param_grid: dict) -> list:
    keys = list(param_grid.keys())
    combos = itertools.product(*(param_grid[k] for k in keys))
    return [dict(zip(keys, c)) for c in combos]


def precompute_returns(
    prices: dict,
    indicator_fn,
    param_grid: dict,
    mode: str,
    cost_bps: float,
    membership: dict = None,
):
    combos = expand_param_grid(param_grid)
    keys = [tuple(sorted(params.items())) for params in combos]
    cache = {}
    for ticker, df in prices.items():
        signal_matrix = pd.DataFrame(
            {key: indicator_fn(df, **params) for key, params in zip(keys, combos)}
        )
        returns = backtest_signal_matrix(df["close"], signal_matrix, mode=mode, cost_bps=cost_bps)
        if membership is not None:
            is_member = membership.get(ticker)
            is_member = (
                is_member.reindex(returns.index).fillna(False)
                if is_member is not None
                else pd.Series(False, index=returns.index)
            )
            returns = returns.where(is_member, np.nan)
        cache[ticker] = returns
    return cache, combos


def portfolio_returns_all_combos(cache: dict, tickers, start, end) -> pd.DataFrame:
    frames = []
    for t in tickers:
        df = cache.get(t)
        if df is None:
            continue
        sub = df.loc[start:end]
        if len(sub):
            frames.append(sub)
    if not frames:
        return pd.DataFrame()
    stacked = pd.concat(frames, axis=0)
    return stacked.groupby(stacked.index).mean()


def per_ticker_test_returns(cache: dict, tickers, param_key, start, end) -> dict:
    out = {}
    for t in tickers:
        df = cache.get(t)
        if df is None or param_key not in df.columns:
            continue
        sub = df[param_key].loc[start:end]
        if len(sub):
            out[t] = sub
    return out


def run_walkforward(
    prices: dict,
    indicator_fn,
    param_grid: dict,
    train_days: int,
    test_days: int,
    mode: str = "long_short",
    cost_bps: float = COST_BPS,
    membership: dict = None,
) -> dict:
    all_index = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in prices.values()])))

    n_splits = (len(all_index) - train_days) // test_days
    if n_splits < 1:
        raise ValueError("not enough history for the requested window sizes")

    times = pd.Series(all_index)

    cv = WalkForwardSplit(
        n_splits=n_splits,
        test_size=test_days,
        train_size=train_days,
        window="sliding",
        prediction_times=times,
        evaluation_times=times,
    )

    cache, combos = precompute_returns(
        prices, indicator_fn, param_grid, mode, cost_bps, membership=membership
    )
    keys = [tuple(sorted(params.items())) for params in combos]
    tickers = list(prices.keys())

    window_results = []
    stitched_segments = []
    for train_idx, test_idx in cv.split(all_index):
        train_start, train_end = all_index[train_idx[0]], all_index[train_idx[-1]]
        test_start, test_end = all_index[test_idx[0]], all_index[test_idx[-1]]

        train_returns = portfolio_returns_all_combos(cache, tickers, train_start, train_end)
        train_scores = {}
        for key in keys:
            ret = (
                train_returns[key].dropna()
                if key in train_returns.columns
                else pd.Series(dtype=float)
            )
            train_scores[key] = sharpe_ratio(ret) if len(ret) else -np.inf

        ranked = sorted(train_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_key, best_train_sharpe = ranked[0]
        best_params = dict(best_key)

        test_returns = portfolio_returns_all_combos(cache, tickers, test_start, test_end)
        test_ret = (
            test_returns[best_key].dropna()
            if best_key in test_returns.columns
            else pd.Series(dtype=float)
        )
        test_sharpe = sharpe_ratio(test_ret) if len(test_ret) else np.nan
        stitched_segments.append(test_ret)

        window_results.append(
            {
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "best_params": best_params,
                "train_sharpe": best_train_sharpe,
                "test_sharpe": test_sharpe,
                "test_per_ticker": per_ticker_test_returns(
                    cache, tickers, best_key, test_start, test_end
                ),
                "param_rank": ranked,
            }
        )

    stitched = (
        pd.concat(stitched_segments).sort_index() if stitched_segments else pd.Series(dtype=float)
    )
    stitched = stitched[~stitched.index.duplicated(keep="first")]
    return {
        "windows": window_results,
        "stitched": stitched,
        "combos_tested": combos,
        "n_combos_tested": len(combos) * len(window_results),
    }


def walk_forward_efficiency(window_results: list) -> float:
    is_vals = [w["train_sharpe"] for w in window_results if np.isfinite(w["train_sharpe"])]
    oos_vals = [w["test_sharpe"] for w in window_results if np.isfinite(w["test_sharpe"])]
    if not is_vals or not oos_vals or np.mean(is_vals) == 0:
        return np.nan
    return float(np.mean(oos_vals) / np.mean(is_vals))
