import numpy as np
import pandas as pd

from config import TRADING_DAYS_YEAR


def sharpe_ratio(returns: pd.Series, freq: int = TRADING_DAYS_YEAR, rfr: float = 0.0) -> float:
    if returns.std(ddof=1) == 0 or len(returns) < 2:
        return 0.0
    excess = returns - rfr / freq
    return float(np.sqrt(freq) * excess.mean() / excess.std(ddof=1))


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    curve = equity_curve(returns)
    running_max = curve.cummax()
    dd = curve / running_max - 1
    return float(dd.min()) if len(dd) else 0.0


def monthly_returns(returns: pd.Series) -> pd.Series:
    if len(returns) == 0:
        return returns
    return (1 + returns).resample("ME").prod() - 1


def months_in_profit(returns: pd.Series):
    m = monthly_returns(returns)
    n = len(m)
    count = int((m > 0).sum())
    pct = float(count / n) if n else 0.0
    return count, pct, n


def avg_monthly_pnl(returns: pd.Series) -> float:
    m = monthly_returns(returns)
    return float(m.mean()) if len(m) else 0.0


def net_return_pct(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    return float((1 + returns).prod() - 1) * 100


def annualized_return(returns: pd.Series, freq: int = TRADING_DAYS_YEAR) -> float:
    n = len(returns)
    if n == 0:
        return 0.0
    total = (1 + returns).prod()
    years = n / freq
    if years <= 0 or total <= 0:
        return -1.0
    return float(total ** (1 / years) - 1)


def annualized_vol(returns: pd.Series, freq: int = TRADING_DAYS_YEAR) -> float:
    return float(returns.std(ddof=1) * np.sqrt(freq)) if len(returns) > 1 else 0.0


def compute_all_metrics(returns: pd.Series) -> dict:
    returns = returns.dropna()
    count, pct, n_months = months_in_profit(returns)
    return {
        "sharpe": sharpe_ratio(returns),
        "annualized_return_pct": annualized_return(returns) * 100,
        "annualized_vol_pct": annualized_vol(returns) * 100,
        "max_drawdown_pct": max_drawdown(returns) * 100,
        "net_return_pct": net_return_pct(returns),
        "months_in_profit_count": count,
        "months_in_profit_pct": pct * 100,
        "n_months": n_months,
        "avg_monthly_pnl_pct": avg_monthly_pnl(returns) * 100,
        "n_days": int(len(returns)),
    }
