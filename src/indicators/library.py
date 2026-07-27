import numpy as np
import pandas as pd

from indicators import ta


def _persist(raw: pd.Series) -> pd.Series:
    out = raw.replace(0, np.nan).ffill().fillna(0)
    return out


def _select(cond_pos, cond_neg) -> pd.Series:
    return pd.Series(np.select([cond_pos, cond_neg], [1, -1], default=0), index=cond_pos.index)


def sma_crossover(df, fast=20, slow=100):
    f, s = ta.sma(df["close"], fast), ta.sma(df["close"], slow)
    return np.sign(f - s).fillna(0)


def ema_crossover(df, fast=12, slow=50):
    f, s = ta.ema(df["close"], fast), ta.ema(df["close"], slow)
    return np.sign(f - s).fillna(0)


def macd_cross(df, fast=12, slow=26, signal=9):
    macd_line = ta.ema(df["close"], fast) - ta.ema(df["close"], slow)
    signal_line = ta.ema(macd_line, signal)
    return np.sign(macd_line - signal_line).fillna(0)


def adx_trend(df, period=14, threshold=25):
    adx_val, plus_di, minus_di = ta.adx(df["high"], df["low"], df["close"], period)
    trend = np.sign(plus_di - minus_di)
    return trend.where(adx_val > threshold, 0).fillna(0)


def psar_trend(df, af_step=0.02, af_max=0.2):
    _, trend = ta.parabolic_sar(df["high"], df["low"], df["close"], af_step, af_max)
    return trend.astype(float)


def rsi_reversion(df, period=14, lower=30, upper=70):
    r = ta.rsi(df["close"], period)
    return _select(r < lower, r > upper)


def stochastic_cross(df, k_period=14, d_period=3, lower=20, upper=80):
    k, _ = ta.stochastic(df["high"], df["low"], df["close"], k_period, d_period)
    return _select(k < lower, k > upper)


def roc_momentum(df, period=10):
    r = ta.roc(df["close"], period)
    return np.sign(r).fillna(0)


def cci_breakout(df, period=20, threshold=100):
    c = ta.cci(df["high"], df["low"], df["close"], period)
    return _select(c > threshold, c < -threshold)


def williams_r_reversion(df, period=14, lower=-80, upper=-20):
    wr = ta.williams_r(df["high"], df["low"], df["close"], period)
    return _select(wr < lower, wr > upper)


def bollinger_reversion(df, period=20, num_std=2.0):
    _, upper, lower = ta.bollinger(df["close"], period, num_std)
    return _select(df["close"] < lower, df["close"] > upper)


def atr_breakout(df, period=20, mult=1.5):
    mid = ta.sma(df["close"], period)
    band = mult * ta.atr(df["high"], df["low"], df["close"], period)
    raw = _select(df["close"] > mid + band, df["close"] < mid - band)
    return _persist(raw)


def keltner_breakout(df, period=20, mult=1.5):
    _, upper, lower = ta.keltner(df["high"], df["low"], df["close"], period, mult)
    raw = _select(df["close"] > upper, df["close"] < lower)
    return _persist(raw)


def donchian_breakout(df, period=20):
    upper, lower = ta.donchian(df["high"], df["low"], period)
    raw = _select(df["close"] > upper.shift(1), df["close"] < lower.shift(1))
    return _persist(raw)


def vol_regime_filter(df, vol_period=20, sma_period=100, pct_lookback=252, pct_threshold=0.5):
    ret = df["close"].pct_change()
    realized_vol = ret.rolling(vol_period, min_periods=vol_period).std()
    vol_rank = realized_vol.rolling(pct_lookback, min_periods=vol_period).rank(pct=True)
    trend = np.sign(df["close"] - ta.sma(df["close"], sma_period))
    return trend.where(vol_rank < pct_threshold, 0).fillna(0)


def obv_trend(df, period=20):
    o = ta.obv(df["close"], df["volume"])
    return np.sign(o - ta.sma(o, period)).fillna(0)


def cmf_threshold(df, period=20, threshold=0.0):
    c = ta.cmf(df["high"], df["low"], df["close"], df["volume"], period)
    return _select(c > threshold, c < -threshold)


def mfi_reversion(df, period=14, lower=20, upper=80):
    m = ta.mfi(df["high"], df["low"], df["close"], df["volume"], period)
    return _select(m < lower, m > upper)


def ad_line_trend(df, period=20):
    a = ta.ad_line(df["high"], df["low"], df["close"], df["volume"])
    return np.sign(a - ta.ema(a, period)).fillna(0)


def vwap_deviation(df, period=20, band=0.02):
    v = ta.rolling_vwap(df["close"], df["volume"], period)
    return _select(df["close"] > v * (1 + band), df["close"] < v * (1 - band))
