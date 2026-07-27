import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from config import FEATURE_BUILD_N_JOBS, PCA_N_COMPONENTS, TEST_DAYS, TRAIN_DAYS, VOL_NORM_SPAN
from indicators import ta


def build_wide_zscore_returns(
        prices: dict, 
        span: int = VOL_NORM_SPAN,
        n_jobs: int = FEATURE_BUILD_N_JOBS
    ) -> pd.DataFrame:
    tickers = list(prices.keys())
    series = Parallel(n_jobs=n_jobs)(
        delayed(ta.normalized_return)(prices[t]["close"], 1, span) for t in tickers
    )
    return pd.DataFrame(dict(zip(tickers, series)))


def pca_residual_scores(
        wide_z: pd.DataFrame, 
        lookback: int = TRAIN_DAYS, 
        refit_every: int = TEST_DAYS,
        n_components: int = PCA_N_COMPONENTS
    ) -> pd.DataFrame:
    n = len(wide_z)
    residual = pd.DataFrame(np.nan, index=wide_z.index, columns=wide_z.columns)

    for start in range(lookback, n, refit_every):
        train = wide_z.iloc[start - lookback:start]
        cols = train.columns[train.notna().all()]
        if len(cols) < n_components + 1:
            continue

        pca = PCA(n_components=n_components)
        pca.fit(train[cols].to_numpy())

        end = min(start + refit_every, n)
        window = wide_z.iloc[start:end][cols]
        valid_rows = window.notna().all(axis=1)
        x = window.loc[valid_rows].to_numpy()
        if len(x) == 0:
            continue

        centered = x - pca.mean_
        recon = centered @ pca.components_.T @ pca.components_ + pca.mean_
        residual.loc[window.index[valid_rows], cols] = x - recon

    return residual


def build_panel_labels_pca(prices: dict, horizon: int) -> pd.DataFrame:
    wide_z = build_wide_zscore_returns(prices)
    residual = pca_residual_scores(wide_z)

    fwd = residual.rolling(horizon).sum().shift(-horizon)
    any_missing = residual.isna().rolling(horizon).max().shift(-horizon).astype(bool)
    fwd = fwd.where(~any_missing)

    dates = wide_z.index
    eval_dates = pd.Series(dates).shift(-horizon).values
    eval_map = dict(zip(dates, eval_dates))

    long = fwd.stack(future_stack=True).rename("fwd_return").reset_index()
    long.columns = ["date", "ticker", "fwd_return"]
    long["eval_date"] = long["date"].map(eval_map)
    return long
