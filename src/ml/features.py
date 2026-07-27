import pandas as pd
from joblib import Parallel, delayed

from config import FEATURE_BUILD_N_JOBS
from indicators import ta


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    feats = pd.DataFrame(index=df.index)

    feats["ret_1"] = ta.normalized_return(close, period=1)
    feats["ret_5"] = ta.normalized_return(close, period=5)
    feats["ret_20"] = ta.normalized_return(close, period=20)

    feats["sma_ratio_20_100"] = ta.sma(close, 20) / ta.sma(close, 100) - 1
    feats["ema_ratio_12_50"] = ta.ema(close, 12) / ta.ema(close, 50) - 1

    macd_line = ta.ema(close, 12) - ta.ema(close, 26)
    feats["macd_hist"] = macd_line - ta.ema(macd_line, 9)

    adx_val, plus_di, minus_di = ta.adx(high, low, close, 14)
    feats["adx"] = adx_val
    feats["di_diff"] = plus_di - minus_di

    feats["rsi_14"] = ta.rsi(close, 14)
    k, _ = ta.stochastic(high, low, close, 14, 3)
    feats["stoch_k"] = k
    feats["roc_10"] = ta.roc(close, 10)
    feats["williams_r_14"] = ta.williams_r(high, low, close, 14)

    atr_14 = ta.atr(high, low, close, 14)
    feats["atr_norm"] = atr_14 / close
    d_upper, d_lower = ta.donchian(high, low, 20)
    feats["donchian_pos"] = (close - d_lower) / (d_upper - d_lower)
    _, k_upper, k_lower = ta.keltner(high, low, close, 20, 1.5)
    feats["keltner_pos"] = (close - k_lower) / (k_upper - k_lower)
    feats["realized_vol_20"] = close.pct_change().rolling(20, min_periods=20).std()

    sar, _ = ta.parabolic_sar(high, low, close)
    feats["psar_dist"] = (close - sar) / atr_14

    feats["obv_slope_5"] = ta.obv(close, volume).diff(5)
    feats["cmf_20"] = ta.cmf(high, low, close, volume, 20)
    feats["mfi_14"] = ta.mfi(high, low, close, volume, 14)
    vol_mean = volume.rolling(20, min_periods=20).mean()
    vol_std = volume.rolling(20, min_periods=20).std()
    feats["vol_zscore_20"] = (volume - vol_mean) / vol_std

    return feats


XS_RANK_FEATURES = [
    "sma_ratio_20_100",
    "ema_ratio_12_50",
    "macd_hist",
    "atr_norm",
    "donchian_pos",
    "keltner_pos",
    "roc_10",
    "psar_dist",
]

FEATURE_NAMES = [
    "ret_1",
    "ret_5",
    "ret_20",
    "sma_ratio_20_100",
    "ema_ratio_12_50",
    "macd_hist",
    "adx",
    "di_diff",
    "rsi_14",
    "stoch_k",
    "roc_10",
    "williams_r_14",
    "atr_norm",
    "donchian_pos",
    "keltner_pos",
    "realized_vol_20",
    "psar_dist",
    "obv_slope_5",
    "cmf_20",
    "mfi_14",
    "vol_zscore_20",
] + [f"{c}_xs" for c in XS_RANK_FEATURES]


def _build_features_one(ticker: str, df: pd.DataFrame) -> pd.DataFrame:
    f = build_features(df)
    f["ticker"] = ticker
    f["close"] = df["close"]
    return f


def build_panel_features(prices: dict, n_jobs: int = FEATURE_BUILD_N_JOBS) -> pd.DataFrame:
    frames = Parallel(n_jobs=n_jobs)(
        delayed(_build_features_one)(ticker, df) for ticker, df in prices.items()
    )
    panel = pd.concat(frames, axis=0)
    panel.index.name = "date"
    panel = panel.reset_index()

    for col in XS_RANK_FEATURES:
        panel[f"{col}_xs"] = panel.groupby("date")[col].rank(pct=True)

    return panel
