from indicators import library as lib

INDICATOR_REGISTRY = {
    # Trend indicators
    "sma_crossover": {
        "family": "trend",
        "fn": lib.sma_crossover,
        "default_params": {"fast": 20, "slow": 100},
        "param_grid": {"fast": [10, 20, 30], "slow": [80, 100, 150]},
    },
    "ema_crossover": {
        "family": "trend",
        "fn": lib.ema_crossover,
        "default_params": {"fast": 12, "slow": 50},
        "param_grid": {"fast": [8, 12, 20], "slow": [40, 50, 80]},
    },
    "macd_cross": {
        "family": "trend",
        "fn": lib.macd_cross,
        "default_params": {"fast": 12, "slow": 26, "signal": 9},
        "param_grid": {"fast": [8, 12], "slow": [21, 26], "signal": [5, 9]},
    },
    "adx_trend": {
        "family": "trend",
        "fn": lib.adx_trend,
        "default_params": {"period": 14, "threshold": 25},
        "param_grid": {"period": [10, 14, 20], "threshold": [20, 25, 30]},
    },
    "psar_trend": {
        "family": "trend",
        "fn": lib.psar_trend,
        "default_params": {"af_step": 0.02, "af_max": 0.2},
        "param_grid": {"af_step": [0.01, 0.02, 0.03], "af_max": [0.2, 0.3]},
    },

    # Momentum indicators
    "rsi_reversion": {
        "family": "momentum",
        "fn": lib.rsi_reversion,
        "default_params": {"period": 14, "lower": 30, "upper": 70},
        "param_grid": {"period": [7, 14, 21], "lower": [20, 30], "upper": [70, 80]},
    },
    "stochastic_cross": {
        "family": "momentum",
        "fn": lib.stochastic_cross,
        "default_params": {"k_period": 14, "d_period": 3, "lower": 20, "upper": 80},
        "param_grid": {"k_period": [9, 14, 21], "lower": [10, 20], "upper": [80, 90]},
    },
    "roc_momentum": {
        "family": "momentum",
        "fn": lib.roc_momentum,
        "default_params": {"period": 10},
        "param_grid": {"period": [5, 10, 20, 40]},
    },
    "cci_breakout": {
        "family": "momentum",
        "fn": lib.cci_breakout,
        "default_params": {"period": 20, "threshold": 100},
        "param_grid": {"period": [14, 20, 30], "threshold": [80, 100, 150]},
    },
    "williams_r_reversion": {
        "family": "momentum",
        "fn": lib.williams_r_reversion,
        "default_params": {"period": 14, "lower": -80, "upper": -20},
        "param_grid": {"period": [7, 14, 21], "lower": [-90, -80], "upper": [-20, -10]},
    },

    # Volatility indicators
    "bollinger_reversion": {
        "family": "volatility",
        "fn": lib.bollinger_reversion,
        "default_params": {"period": 20, "num_std": 2.0},
        "param_grid": {"period": [10, 20, 30], "num_std": [1.5, 2.0, 2.5]},
    },
    "atr_breakout": {
        "family": "volatility",
        "fn": lib.atr_breakout,
        "default_params": {"period": 20, "mult": 1.5},
        "param_grid": {"period": [10, 20, 30], "mult": [1.0, 1.5, 2.0]},
    },
    "keltner_breakout": {
        "family": "volatility",
        "fn": lib.keltner_breakout,
        "default_params": {"period": 20, "mult": 1.5},
        "param_grid": {"period": [10, 20, 30], "mult": [1.0, 1.5, 2.0]},
    },
    "donchian_breakout": {
        "family": "volatility",
        "fn": lib.donchian_breakout,
        "default_params": {"period": 20},
        "param_grid": {"period": [10, 20, 55]},
    },
    "vol_regime_filter": {
        "family": "volatility",
        "fn": lib.vol_regime_filter,
        "default_params": {"vol_period": 20, "sma_period": 100, "pct_threshold": 0.5},
        "param_grid": {"vol_period": [10, 20], "sma_period": [50, 100, 150], "pct_threshold": [0.3, 0.5]},
    },

    # Volume indicators
    "obv_trend": {
        "family": "volume",
        "fn": lib.obv_trend,
        "default_params": {"period": 20},
        "param_grid": {"period": [10, 20, 40]},
    },
    "cmf_threshold": {
        "family": "volume",
        "fn": lib.cmf_threshold,
        "default_params": {"period": 20, "threshold": 0.0},
        "param_grid": {"period": [10, 20, 30], "threshold": [0.0, 0.05]},
    },
    "mfi_reversion": {
        "family": "volume",
        "fn": lib.mfi_reversion,
        "default_params": {"period": 14, "lower": 20, "upper": 80},
        "param_grid": {"period": [7, 14, 21], "lower": [10, 20], "upper": [80, 90]},
    },
    "ad_line_trend": {
        "family": "volume",
        "fn": lib.ad_line_trend,
        "default_params": {"period": 20},
        "param_grid": {"period": [10, 20, 40]},
    },
    "vwap_deviation": {
        "family": "volume",
        "fn": lib.vwap_deviation,
        "default_params": {"period": 20, "band": 0.02},
        "param_grid": {"period": [10, 20, 30], "band": [0.01, 0.02, 0.03]},
    },
}


def list_indicators(family: str = None):
    if family is None:
        return list(INDICATOR_REGISTRY.keys())
    return [k for k, v in INDICATOR_REGISTRY.items() if v["family"] == family]


def get_indicator(name: str):
    return INDICATOR_REGISTRY[name]
