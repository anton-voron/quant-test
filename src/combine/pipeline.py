import json

import numpy as np
import pandas as pd

from config import COST_BPS, MODE
from backtest.engine import backtest_signal_matrix
from indicators.registry import INDICATOR_REGISTRY


def load_window_best_params(path, mode: str = MODE) -> dict:
    with open(path) as f:
        records = json.load(f)
    by_strategy = {}
    for r in records:
        if r["mode"] != mode:
            continue
        by_strategy.setdefault(r["strategy"], []).append(r)
    for name in by_strategy:
        by_strategy[name].sort(key=lambda r: r["window_idx"])
    return by_strategy


def _window_lookup(windows: list):
    test_starts = np.array([pd.Timestamp(w["test_start"]).to_datetime64() for w in windows])
    test_ends = np.array([pd.Timestamp(w["test_end"]).to_datetime64() for w in windows])
    keys = [tuple(sorted(w["best_params"].items())) for w in windows]
    unique_keys = sorted(set(keys))
    key_to_col = {k: i for i, k in enumerate(unique_keys)}
    key_col_per_window = np.array([key_to_col[k] for k in keys])
    return test_starts, test_ends, unique_keys, key_col_per_window


def _indicator_oos_series(
    name: str, windows: list, df: pd.DataFrame, lookup_cache: dict
) -> pd.Series:
    if name not in lookup_cache:
        lookup_cache[name] = _window_lookup(windows)
    test_starts, test_ends, unique_keys, key_col_per_window = lookup_cache[name]

    fn = INDICATOR_REGISTRY[name]["fn"]
    sig_cols = pd.concat({i: fn(df, **dict(k)) for i, k in enumerate(unique_keys)}, axis=1)

    oos_start, oos_end = test_starts[0], test_ends[-1]
    dates = df.index[(df.index.values >= oos_start) & (df.index.values <= oos_end)]
    if len(dates) == 0:
        return pd.Series(dtype=float)

    window_idx = np.clip(
        np.searchsorted(test_starts, dates.values, side="right") - 1, 0, len(test_starts) - 1
    )
    col_idx = key_col_per_window[window_idx]
    values = sig_cols.reindex(dates).to_numpy()
    selected = values[np.arange(len(dates)), col_idx]
    return pd.Series(selected, index=dates)


def walkforward_signal_builder(indicator_names: list, combiner_fn, windows_by_strategy: dict):
    lookup_cache = {}

    def build(df: pd.DataFrame) -> pd.Series:
        sigs = {
            name: _indicator_oos_series(name, windows_by_strategy[name], df, lookup_cache)
            for name in indicator_names
        }
        if len(indicator_names) == 1:
            return sigs[indicator_names[0]]
        return combiner_fn(sigs)

    return build


def universe_walkforward_combo_returns(
    prices: dict,
    signal_builders: dict,
    membership: dict = None,
    mode: str = MODE,
    cost_bps: float = COST_BPS,
):
    frames = []
    trade_counts = []
    for ticker, df in prices.items():
        cols = {name: builder(df) for name, builder in signal_builders.items()}
        matrix = pd.concat(cols, axis=1)
        close = df["close"].reindex(matrix.index)
        valid = close.notna()
        matrix = matrix.loc[valid].fillna(0.0)
        close = close.loc[valid]
        if len(close) == 0:
            continue
        returns = backtest_signal_matrix(close, matrix, mode=mode, cost_bps=cost_bps)
        if membership is not None:
            is_member = membership.get(ticker)
            is_member = (
                is_member.reindex(returns.index).fillna(False)
                if is_member is not None
                else pd.Series(False, index=returns.index)
            )
            returns = returns.where(is_member, np.nan)
        frames.append(returns)
        trade_counts.append((matrix.diff().fillna(0) != 0).sum())

    stacked = pd.concat(frames, axis=0)
    wide_returns = stacked.groupby(stacked.index).mean()
    avg_trades_per_ticker = pd.concat(trade_counts, axis=1).mean(axis=1)
    return wide_returns, avg_trades_per_ticker
