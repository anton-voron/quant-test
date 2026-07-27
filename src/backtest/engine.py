import numpy as np
import pandas as pd
import vectorbt as vbt

from config import COST_BPS
from backtest.metrics import compute_all_metrics, sharpe_ratio


def apply_mode(signal_raw, mode: str):
    if mode == "long_only":
        return signal_raw.clip(lower=0)
    if mode == "long_short":
        return signal_raw
    raise ValueError(f"unknown mode {mode}")


def _direction_for(mode: str) -> str:
    return "longonly" if mode == "long_only" else "both"


MAX_ABS_PERIOD_RETURN = 100.0


def _sanitize_returns(net_return):
    net_return = net_return.where(net_return.abs() <= MAX_ABS_PERIOD_RETURN, np.nan)
    return net_return.replace([np.inf, -np.inf], np.nan)


def backtest_signal(
    close: pd.Series, signal_raw: pd.Series, mode: str = "long_short", cost_bps: float = COST_BPS
):
    position = apply_mode(signal_raw, mode).fillna(0.0)
    pf = vbt.Portfolio.from_orders(
        close,
        size=position,
        size_type="targetpercent",
        direction=_direction_for(mode),
        fees=cost_bps / 10000.0,
        init_cash=1.0,
        freq="1D",
    )
    net_return = _sanitize_returns(pf.returns())
    return net_return, position.shift(1).fillna(0.0)


def backtest_signal_matrix(
    close: pd.Series,
    signal_matrix: pd.DataFrame,
    mode: str = "long_short",
    cost_bps: float = COST_BPS,
) -> pd.DataFrame:
    position = apply_mode(signal_matrix, mode).fillna(0.0)
    pf = vbt.Portfolio.from_orders(
        close,
        size=position,
        size_type="targetpercent",
        direction=_direction_for(mode),
        fees=cost_bps / 10000.0,
        init_cash=1.0,
        freq="1D",
    )
    return _sanitize_returns(pf.returns())


def run_indicator_backtest(
    df: pd.DataFrame,
    indicator_fn: callable,
    params: dict,
    mode: str = "long_short",
    cost_bps: float = COST_BPS,
):
    signal_raw = indicator_fn(df, **params)
    net_return, position = backtest_signal(df["close"], signal_raw, mode=mode, cost_bps=cost_bps)
    return net_return, position


def evaluate(
    df: pd.DataFrame,
    indicator_fn: callable,
    params: dict,
    mode: str = "long_short",
    cost_bps: float = COST_BPS,
) -> dict:
    net_return, _ = run_indicator_backtest(df, indicator_fn, params, mode, cost_bps)
    return compute_all_metrics(net_return)


def cost_sensitivity_curve(
    close: pd.Series, signal_raw: pd.Series, mode: str = "long_short", bps_grid=None
) -> pd.DataFrame:
    bps_grid = bps_grid if bps_grid is not None else np.arange(0, 26, 2.5)
    rows = []
    for bps in bps_grid:
        net_return, _ = backtest_signal(close, signal_raw, mode=mode, cost_bps=bps)
        rows.append(
            {
                "cost_bps": float(bps),
                "sharpe": sharpe_ratio(net_return.dropna()),
                "net_return_pct": compute_all_metrics(net_return)["net_return_pct"],
            }
        )
    return pd.DataFrame(rows)
