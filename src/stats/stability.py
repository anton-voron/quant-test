import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def plateau_score(results: pd.DataFrame, score_col: str = "sharpe", tolerance: float = 0.1) -> dict:
    if len(results) == 0:
        return {"plateau_fraction": np.nan, "best_score": np.nan, "mean_near_best": np.nan}
    best = results[score_col].max()
    cutoff = best * (1 - tolerance) if best > 0 else best + abs(best) * tolerance
    near_best = results[results[score_col] >= cutoff]
    return {
        "best_score": float(best),
        "plateau_fraction": float(len(near_best) / len(results)),
        "mean_near_best": float(near_best[score_col].mean()),
        "tolerance": tolerance,
    }


def rank_stability(window_param_ranks: list) -> float:
    rank_series_list = []
    for ranked in window_param_ranks:
        keys = [k for k, _ in ranked]
        ranks = pd.Series(range(1, len(keys) + 1), index=keys)
        rank_series_list.append(ranks)

    corrs = []
    for i in range(len(rank_series_list) - 1):
        common = rank_series_list[i].index.intersection(rank_series_list[i + 1].index)
        if len(common) < 3:
            continue
        rho, _ = spearmanr(rank_series_list[i][common], rank_series_list[i + 1][common])
        if np.isfinite(rho):
            corrs.append(rho)
    return float(np.mean(corrs)) if corrs else np.nan


def breadth(per_ticker_returns: dict) -> dict:
    total, profitable = 0, 0
    for ticker, ret in per_ticker_returns.items():
        ret = ret.dropna()
        if len(ret) == 0:
            continue
        total += 1
        if (1 + ret).prod() - 1 > 0:
            profitable += 1
    return {
        "n_stocks": total,
        "n_profitable": profitable,
        "breadth_pct": float(100 * profitable / total) if total else 0.0,
    }
