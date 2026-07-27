import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649


def annualized_sharpes_to_period_variance(annualized_sharpes, freq: int = 252) -> float:
    period_sharpes = pd.Series(annualized_sharpes) / np.sqrt(freq)
    return float(period_sharpes.var(ddof=1))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    if n_trials <= 1 or sharpe_variance <= 0:
        return 0.0
    e = EULER_MASCHERONI
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sharpe_variance) * ((1 - e) * z1 + e * z2))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int, trial_sharpe_variance: float) -> dict:
    r = returns.dropna().to_numpy()
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return {
            "dsr": np.nan,
            "sr_hat_period": 0.0,
            "sr0_expected_max": np.nan,
            "skew": np.nan,
            "kurtosis": np.nan,
            "n_obs": n,
            "n_trials": n_trials,
        }

    sr_hat = float(r.mean() / r.std(ddof=1))
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    sr0 = expected_max_sharpe(n_trials, trial_sharpe_variance)
    denom = np.sqrt(max(1e-12, 1 - g3 * sr_hat + ((g4 - 1) / 4) * sr_hat**2))
    z = (sr_hat - sr0) * np.sqrt(n - 1) / denom
    dsr = float(norm.cdf(z))
    return {
        "sr_hat_period": sr_hat,
        "sr0_expected_max": sr0,
        "skew": g3,
        "kurtosis": g4,
        "n_obs": n,
        "n_trials": n_trials,
        "z": float(z),
        "dsr": dsr,
    }


def block_bootstrap_sharpe_ci(
    returns: pd.Series,
    n_boot: int = 1000,
    block_size: int = 20,
    ci: float = 0.95,
    freq: int = 252,
    random_state: int = 42,
) -> dict:
    r = returns.dropna().to_numpy()
    n = len(r)
    if n < block_size * 2:
        return {
            "sharpe_mean": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n_boot": 0,
            "block_size": block_size,
        }

    rng = np.random.default_rng(random_state)
    n_blocks = int(np.ceil(n / block_size))
    boot_sharpes = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([r[s : s + block_size] for s in starts])[:n]
        mu, sigma = sample.mean(), sample.std(ddof=1)
        boot_sharpes[b] = np.sqrt(freq) * mu / sigma if sigma > 0 else 0.0

    alpha = (1 - ci) / 2
    return {
        "sharpe_mean": float(boot_sharpes.mean()),
        "ci_lower": float(np.percentile(boot_sharpes, alpha * 100)),
        "ci_upper": float(np.percentile(boot_sharpes, (1 - alpha) * 100)),
        "n_boot": n_boot,
        "block_size": block_size,
    }
