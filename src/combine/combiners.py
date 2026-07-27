import numpy as np
import pandas as pd


def _stack(signals: dict) -> pd.DataFrame:
    return pd.concat(signals, axis=1)


def and_combine(signals: dict) -> pd.Series:
    stacked = _stack(signals)
    all_long = (stacked == 1).all(axis=1)
    all_short = (stacked == -1).all(axis=1)
    return pd.Series(np.select([all_long, all_short], [1, -1], default=0), index=stacked.index)


def or_combine(signals: dict) -> pd.Series:
    stacked = _stack(signals)
    n_long = (stacked == 1).sum(axis=1)
    n_short = (stacked == -1).sum(axis=1)
    long_ok = (n_long > 0) & (n_short == 0)
    short_ok = (n_short > 0) & (n_long == 0)
    return pd.Series(np.select([long_ok, short_ok], [1, -1], default=0), index=stacked.index)


def weighted_vote(signals: dict, weights: dict = None, threshold: float = 0.0) -> pd.Series:
    stacked = _stack(signals)
    if weights is None:
        weights = {k: 1.0 for k in signals}
    w = pd.Series(weights).reindex(stacked.columns).fillna(0.0)
    total_w = w.abs().sum()
    if total_w == 0:
        return pd.Series(0.0, index=stacked.index)
    score = (stacked * w).sum(axis=1) / total_w
    position = score.where(score.abs() > threshold, 0.0)
    return position.clip(-1, 1)


def regime_filter_combine(base: pd.Series, regime_filter: pd.Series) -> pd.Series:
    allow = regime_filter != 0
    return base.where(allow, 0.0)
