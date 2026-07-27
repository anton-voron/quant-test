import numpy as np
import pandas as pd
import talib


def _arr(s: pd.Series) -> np.ndarray:
    return s.to_numpy(dtype=float)


def log_return(price: pd.Series, period: int = 1) -> pd.Series:
    return np.log(price / price.shift(period))


def normalized_return(price: pd.Series, period: int = 1, span: int = 100) -> pd.Series:
    daily_log_ret = log_return(price, 1)
    variance = daily_log_ret.pow(2).ewm(span=span, adjust=False, min_periods=span).mean()
    std = np.sqrt(variance).shift(period)
    ret = log_return(price, period)
    z = (ret / (std * np.sqrt(period))).replace([np.inf, -np.inf], np.nan)
    return z.clip(-10, 10)  # winsorize residual outliers (earnings surprises, spin-off pricing)


def sma(s: pd.Series, period: int) -> pd.Series:
    return pd.Series(talib.SMA(_arr(s), timeperiod=period), index=s.index)


def ema(s: pd.Series, period: int) -> pd.Series:
    return pd.Series(talib.EMA(_arr(s), timeperiod=period), index=s.index)


def atr(high, low, close, period: int) -> pd.Series:
    return pd.Series(
        talib.ATR(_arr(high), _arr(low), _arr(close), timeperiod=period), index=close.index
    )


def rsi(close: pd.Series, period: int) -> pd.Series:
    return pd.Series(talib.RSI(_arr(close), timeperiod=period), index=close.index).fillna(50)


def stochastic(high, low, close, k_period: int, d_period: int):
    slowk, slowd = talib.STOCH(
        _arr(high),
        _arr(low),
        _arr(close),
        fastk_period=k_period,
        slowk_period=1,
        slowk_matype=0,
        slowd_period=d_period,
        slowd_matype=0,
    )
    return pd.Series(slowk, index=close.index), pd.Series(slowd, index=close.index)


def roc(close: pd.Series, period: int) -> pd.Series:
    return pd.Series(talib.ROC(_arr(close), timeperiod=period), index=close.index)


def cci(high, low, close, period: int) -> pd.Series:
    return pd.Series(
        talib.CCI(_arr(high), _arr(low), _arr(close), timeperiod=period), index=close.index
    )


def williams_r(high, low, close, period: int) -> pd.Series:
    return pd.Series(
        talib.WILLR(_arr(high), _arr(low), _arr(close), timeperiod=period), index=close.index
    )


def bollinger(close: pd.Series, period: int, num_std: float):
    upper, mid, lower = talib.BBANDS(
        _arr(close), timeperiod=period, nbdevup=num_std, nbdevdn=num_std, matype=0
    )
    idx = close.index
    return pd.Series(mid, index=idx), pd.Series(upper, index=idx), pd.Series(lower, index=idx)


def donchian(high, low, period: int):
    upper = high.rolling(period, min_periods=period).max()
    lower = low.rolling(period, min_periods=period).min()
    return upper, lower


def keltner(high, low, close, period: int, mult: float):
    mid = ema(close, period)
    rng = atr(high, low, close, period)
    upper = mid + mult * rng
    lower = mid - mult * rng
    return mid, upper, lower


def adx(high, low, close, period: int):
    h, l, c = _arr(high), _arr(low), _arr(close)
    adx_val = talib.ADX(h, l, c, timeperiod=period)
    plus_di = talib.PLUS_DI(h, l, c, timeperiod=period)
    minus_di = talib.MINUS_DI(h, l, c, timeperiod=period)
    idx = close.index
    return (
        pd.Series(adx_val, index=idx),
        pd.Series(plus_di, index=idx),
        pd.Series(minus_di, index=idx),
    )


def parabolic_sar(high, low, close, af_step: float = 0.02, af_max: float = 0.2):
    sar = talib.SAR(_arr(high), _arr(low), acceleration=af_step, maximum=af_max)
    sar_s = pd.Series(sar, index=close.index)
    trend = np.sign(close - sar_s).replace(0, 1.0)
    return sar_s, trend


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return pd.Series(talib.OBV(_arr(close), _arr(volume)), index=close.index)


def cmf(high, low, close, volume, period: int) -> pd.Series:
    mfm = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    mfv = mfm * volume
    return (
        mfv.rolling(period, min_periods=period).sum()
        / volume.rolling(period, min_periods=period).sum()
    )


def mfi(high, low, close, volume, period: int) -> pd.Series:
    out = talib.MFI(_arr(high), _arr(low), _arr(close), _arr(volume), timeperiod=period)
    return pd.Series(out, index=close.index).fillna(50)


def ad_line(high, low, close, volume) -> pd.Series:
    return pd.Series(talib.AD(_arr(high), _arr(low), _arr(close), _arr(volume)), index=close.index)


def rolling_vwap(close, volume, period: int) -> pd.Series:
    pv = (close * volume).rolling(period, min_periods=period).sum()
    v = volume.rolling(period, min_periods=period).sum()
    return pv / v.replace(0, np.nan)
