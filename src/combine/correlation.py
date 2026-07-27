import pandas as pd

from config import COST_BPS, MODE
from backtest.engine import backtest_signal
from indicators.registry import INDICATOR_REGISTRY


def compute_return_streams(
    df: pd.DataFrame, indicator_names=None, mode: str = MODE, cost_bps: float = COST_BPS
) -> pd.DataFrame:
    indicator_names = indicator_names or list(INDICATOR_REGISTRY.keys())
    streams = {}
    for name in indicator_names:
        spec = INDICATOR_REGISTRY[name]
        signal_raw = spec["fn"](df, **spec["default_params"])
        net_return, _ = backtest_signal(df["close"], signal_raw, mode=mode, cost_bps=cost_bps)
        streams[name] = net_return
    return pd.DataFrame(streams)


def correlation_matrix(return_streams: pd.DataFrame) -> pd.DataFrame:
    return return_streams.corr()
