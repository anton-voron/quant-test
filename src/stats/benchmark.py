import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import TRADING_DAYS_YEAR


def equal_weight_returns(prices: dict) -> pd.Series:
    daily = pd.concat({t: df["close"].pct_change() for t, df in prices.items()}, axis=1)
    return daily.mean(axis=1, skipna=True).dropna()


def alpha_beta(strategy_ret: pd.Series, benchmark_ret: pd.Series) -> dict:
    aligned = pd.concat(
        [strategy_ret.rename("strategy"), benchmark_ret.rename("benchmark")], axis=1, join="inner"
    ).dropna()

    if len(aligned) < 30:
        return {"alpha_annual_pct": np.nan, "beta": np.nan, "alpha_tstat": np.nan}

    x = sm.add_constant(aligned["benchmark"])
    model = sm.OLS(aligned["strategy"], x).fit()
    alpha_daily = model.params["const"]

    return {
        "alpha_annual_pct": ((1 + alpha_daily) ** TRADING_DAYS_YEAR - 1) * 100,
        "beta": float(model.params["benchmark"]),
        "alpha_tstat": float(model.tvalues["const"]),
    }
