import json

import numpy as np
import pandas as pd

from config import (
    APPLY_SURVIVORSHIP,
    BENCHMARK_TICKER,
    COST_BPS,
    RESULTS_DIR,
    START_DATE,
    TEST_DAYS,
    TRAIN_DAYS,
)
from data.loader import get_benchmark, get_prices
from data.universe import daily_membership_mask, load_universe
from indicators.registry import INDICATOR_REGISTRY
from backtest.metrics import compute_all_metrics
from stats.benchmark import alpha_beta, equal_weight_returns
from stats.multiple_testing import (
    annualized_sharpes_to_period_variance,
    block_bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
)
from stats.stability import plateau_score, rank_stability
from walkforward.core import run_walkforward, walk_forward_efficiency


def breadth(window_results: list) -> float:
    per_ticker = {}
    for w in window_results:
        for ticker, ret in w["test_per_ticker"].items():
            per_ticker.setdefault(ticker, []).append(ret)
    if not per_ticker:
        return float("nan")
    profitable = 0
    for chunks in per_ticker.values():
        combined = pd.concat(chunks).sort_index()
        combined = combined[~combined.index.duplicated(keep="first")]
        if (1 + combined).prod() - 1 > 0:
            profitable += 1
    return profitable / len(per_ticker)


def param_grid_stability(window_results: list) -> dict:
    """How robust is the per-window walk-forward parameter selection?

    plateau_fraction: fraction of the grid within 10% of that window's best in-sample
    Sharpe, averaged across windows (low = the winner is an isolated spike, not a
    genuine regional optimum). rank_stability: Spearman correlation of the full
    param ranking between consecutive windows (low = the "best" params are unstable
    noise rather than a persistent effect).
    """
    plateau_fracs = [
        plateau_score(pd.DataFrame({"sharpe": [s for _, s in w["param_rank"]]}))["plateau_fraction"]
        for w in window_results
        if w["param_rank"]
    ]
    return {
        "plateau_fraction": float(np.nanmean(plateau_fracs)) if plateau_fracs else np.nan,
        "param_rank_stability": rank_stability([w["param_rank"] for w in window_results]),
    }


def build_membership_mask(prices: dict, start: str, all_index: pd.DatetimeIndex) -> dict:
    universe = load_universe(start)
    mask_df = daily_membership_mask(universe["monthly_panel"], all_index)
    return {t: mask_df[t] for t in prices if t in mask_df.columns}


def _date_str(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def window_records_for(strategy: str, mode: str, window_results: list) -> list:
    return [
        {
            "strategy": strategy,
            "mode": mode,
            "window_idx": i,
            "train_start": _date_str(w["train_start"]),
            "train_end": _date_str(w["train_end"]),
            "test_start": _date_str(w["test_start"]),
            "test_end": _date_str(w["test_end"]),
            "best_params": w["best_params"],
        }
        for i, w in enumerate(window_results)
    ]


def save_window_best_params(window_records: list, apply_survivorship: bool) -> None:
    out_path = RESULTS_DIR / f"{'with_mask_' if apply_survivorship else ''}window_best_params.json"
    with open(out_path, "w") as f:
        json.dump(window_records, f, indent=2)
    print(f"Saved {len(window_records)} per-window best-param records to {out_path}")


def run_all(
    tickers=None,
    modes=("long_only", "long_short"),
    train_days=TRAIN_DAYS,
    test_days=TEST_DAYS,
    cost_bps=COST_BPS,
    apply_survivorship=APPLY_SURVIVORSHIP,
) -> pd.DataFrame:

    if tickers is None:
        tickers = load_universe(START_DATE)["all_tickers"]
    prices = get_prices(tickers, start=START_DATE)
    print(f"Using {len(prices)}/{len(tickers)} tickers with cached data")

    all_index = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in prices.values()])))
    membership = (
        build_membership_mask(prices, START_DATE, all_index) if apply_survivorship else None
    )
    print(
        f"survivorship-bias point-in-time membership mask: {'ON' if apply_survivorship else 'OFF'}"
    )

    spy_df = get_benchmark(BENCHMARK_TICKER, START_DATE)
    spy_ret = spy_df["close"].pct_change().dropna()
    ew_ret = equal_weight_returns(prices)

    rows = []
    window_records = []
    returns_by_key = {}
    test_index_ref = None
    for name, spec in INDICATOR_REGISTRY.items():
        for mode in modes:

            result = run_walkforward(
                prices,
                spec["fn"],
                spec["param_grid"],
                train_days=train_days,
                test_days=test_days,
                mode=mode,
                cost_bps=cost_bps,
                membership=membership,
            )

            window_records.extend(window_records_for(name, mode, result["windows"]))

            stitched = result["stitched"]
            returns_by_key[(name, mode)] = stitched
            if test_index_ref is None and len(stitched):
                test_index_ref = stitched.index

            metrics = compute_all_metrics(stitched)
            wfe = walk_forward_efficiency(result["windows"])
            br = breadth(result["windows"])
            stability = param_grid_stability(result["windows"])
            boot = block_bootstrap_sharpe_ci(stitched)

            spy_stats = alpha_beta(stitched, spy_ret)
            ew_stats = alpha_beta(stitched, ew_ret)

            rows.append(
                {
                    "strategy": name,
                    "family": spec["family"],
                    "mode": mode,
                    "n_windows": len(result["windows"]),
                    "n_combos_tested": result["n_combos_tested"],
                    "walk_forward_efficiency": wfe,
                    "breadth_pct": br * 100,
                    **metrics,
                    "sharpe_ci_lower": boot["ci_lower"],
                    "sharpe_ci_upper": boot["ci_upper"],
                    "plateau_fraction": stability["plateau_fraction"],
                    "param_rank_stability": stability["param_rank_stability"],
                    "spy_alpha_annual_pct": spy_stats["alpha_annual_pct"],
                    "spy_beta": spy_stats["beta"],
                    "spy_alpha_tstat": spy_stats["alpha_tstat"],
                    "ew_alpha_annual_pct": ew_stats["alpha_annual_pct"],
                    "ew_beta": ew_stats["beta"],
                    "ew_alpha_tstat": ew_stats["alpha_tstat"],
                }
            )
            print(
                f"{name:24s} {mode:12s}  sharpe= {metrics['sharpe']:.2f}  "
                f"[{boot['ci_lower']:.2f}, {boot['ci_upper']:.2f}]  "
                f"wfe={wfe:.2f}  breadth={br * 100:.1f}%  "
                f"plateau={stability['plateau_fraction']:.2f}  "
                f"rank_stab={stability['param_rank_stability']:.2f}  "
                f"spy_alpha= {spy_stats['alpha_annual_pct']:.1f}%  spy_beta= {spy_stats['beta']:.2f}  "
                f"ew_alpha= {ew_stats['alpha_annual_pct']:.1f}%  ew_beta= {ew_stats['beta']:.2f}"
            )

    if test_index_ref is not None:
        spy_oos = spy_ret.reindex(test_index_ref).dropna()
        ew_oos = ew_ret.reindex(test_index_ref).dropna()
        for label, ret in [("SPY_buy_and_hold", spy_oos), ("EW_basket_buy_and_hold", ew_oos)]:
            m = compute_all_metrics(ret)
            rows.append(
                {
                    "strategy": label,
                    "family": "benchmark",
                    "mode": "n/a",
                    "n_windows": np.nan,
                    "n_combos_tested": np.nan,
                    "walk_forward_efficiency": np.nan,
                    "breadth_pct": np.nan,
                    **m,
                    "sharpe_ci_lower": np.nan,
                    "sharpe_ci_upper": np.nan,
                    "plateau_fraction": np.nan,
                    "param_rank_stability": np.nan,
                    "spy_alpha_annual_pct": np.nan,
                    "spy_beta": np.nan,
                    "spy_alpha_tstat": np.nan,
                    "ew_alpha_annual_pct": np.nan,
                    "ew_beta": np.nan,
                    "ew_alpha_tstat": np.nan,
                }
            )

    results = pd.DataFrame(rows).sort_values("sharpe", ascending=False)

    # Deflated Sharpe ratio: corrects each strategy's Sharpe for having picked the
    # best of the candidate indicator strategies compared *within its own mode* (a
    # separate, coarser multiple-testing correction than plateau/rank stability
    # above, which instead interrogates the *nested* per-window parameter search).
    # Split by mode because long_only and long_short are systematically different
    # strategy families here (very different mean Sharpe), not just noisier draws
    # of the same trial -- pooling them would inflate the "luck" variance DSR
    # corrects for and understate every strategy's significance.
    dsr_values = pd.Series(np.nan, index=results.index)
    is_strategy = results["family"] != "benchmark"
    for mode, group in results.loc[is_strategy].groupby("mode"):
        trial_var = annualized_sharpes_to_period_variance(group["sharpe"])
        n_trials = len(group)
        for idx, row in group.iterrows():
            key = (row["strategy"], row["mode"])
            if key in returns_by_key:
                dsr_values[idx] = deflated_sharpe_ratio(returns_by_key[key], n_trials, trial_var)["dsr"]
    results["deflated_sharpe_ratio"] = dsr_values

    out_path = RESULTS_DIR / f"{'with_mask_' if apply_survivorship else ''}indicator_results.csv"
    results.to_csv(out_path, index=False)
    print(f"\nSaved {len(results)} rows to {out_path}")

    save_window_best_params(window_records, apply_survivorship)
    return results


if __name__ == "__main__":
    run_all()
