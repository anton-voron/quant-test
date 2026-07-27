import numpy as np
import pandas as pd

from config import (
    APPLY_SURVIVORSHIP,
    BENCHMARK_TICKER,
    COST_BPS,
    MODE,
    RESULTS_DIR,
    START_DATE,
    TRADING_DAYS_YEAR,
)
from data.loader import get_benchmark, get_prices
from data.universe import load_universe
from combine.combiners import and_combine, or_combine, regime_filter_combine, weighted_vote
from combine.pipeline import (
    load_window_best_params,
    universe_walkforward_combo_returns,
    walkforward_signal_builder,
)
from backtest.metrics import compute_all_metrics
from stats.benchmark import alpha_beta, equal_weight_returns
from stats.multiple_testing import (
    annualized_sharpes_to_period_variance,
    block_bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
)
from run_indicators import build_membership_mask


def screen_pairs_by_analytical_sharpe(
    single_returns: pd.DataFrame,
    corr: pd.DataFrame,
    n_sharpe: int = 5,
    n_uplift: int = 5,
    freq: int = TRADING_DAYS_YEAR,
) -> dict:
    mean = single_returns.mean()
    std = single_returns.std()
    names = mean.index
    n = len(names)

    mean_a, mean_b = mean.values[:, None], mean.values[None, :]
    std_a, std_b = std.values[:, None], std.values[None, :]
    rho = corr.values

    mean_combo = 0.5 * (mean_a + mean_b)
    var_combo = 0.25 * (std_a**2 + std_b**2 + 2 * rho * std_a * std_b)
    sharpe_combo = mean_combo / np.sqrt(var_combo) * np.sqrt(freq)
    sharpe_combo_df = pd.DataFrame(sharpe_combo, index=names, columns=names)

    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    pairs = sharpe_combo_df.where(upper).stack().rename("sharpe_combo").reset_index()
    pairs.columns = ["ind_a", "ind_b", "sharpe_combo"]

    single_sharpe = mean / std * np.sqrt(freq)
    pairs["sharpe_a"] = pairs["ind_a"].map(single_sharpe)
    pairs["sharpe_b"] = pairs["ind_b"].map(single_sharpe)
    pairs["best_component"] = pairs[["sharpe_a", "sharpe_b"]].max(axis=1)
    pairs["uplift"] = pairs["sharpe_combo"] - pairs["best_component"]
    pairs["rho"] = [corr.loc[a, b] for a, b in zip(pairs["ind_a"], pairs["ind_b"])]
    pairs = pairs.sort_values("uplift", ascending=False)

    promising = pairs[pairs["uplift"] > 0]
    by_sharpe = promising.sort_values("sharpe_combo", ascending=False).head(n_sharpe)
    by_uplift = promising.sort_values("uplift", ascending=False).head(n_uplift)
    selected_pairs = sorted(
        set(zip(by_sharpe["ind_a"], by_sharpe["ind_b"]))
        | set(zip(by_uplift["ind_a"], by_uplift["ind_b"]))
    )

    redundant = pairs.loc[pairs["rho"].idxmax()]

    return {
        "pairs_table": pairs,
        "selected_pairs": selected_pairs,
        "most_redundant_pair": (redundant["ind_a"], redundant["ind_b"]),
    }


def metrics_row(
    name: str, ret: pd.Series, spy_ret: pd.Series, ew_ret: pd.Series, trades: float
) -> dict:
    m = compute_all_metrics(ret)
    boot = block_bootstrap_sharpe_ci(ret)
    spy_stats = alpha_beta(ret, spy_ret)
    ew_stats = alpha_beta(ret, ew_ret)
    return {
        "strategy": name,
        "avg_trades_per_ticker": trades,
        **m,
        "sharpe_ci_lower": boot["ci_lower"],
        "sharpe_ci_upper": boot["ci_upper"],
        "spy_alpha_annual_pct": spy_stats["alpha_annual_pct"],
        "spy_beta": spy_stats["beta"],
        "spy_alpha_tstat": spy_stats["alpha_tstat"],
        "ew_alpha_annual_pct": ew_stats["alpha_annual_pct"],
        "ew_beta": ew_stats["beta"],
        "ew_alpha_tstat": ew_stats["alpha_tstat"],
    }


def run_optimized(tickers=None, cost_bps=COST_BPS, apply_survivorship=APPLY_SURVIVORSHIP):
    if tickers is None:
        tickers = load_universe(START_DATE)["all_tickers"]
    prices = get_prices(tickers, start=START_DATE)
    print(f"Using {len(prices)}/{len(tickers)} tickers with cached data")

    all_index = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in prices.values()])))
    membership = build_membership_mask(prices, START_DATE, all_index)

    spy_ret = get_benchmark(BENCHMARK_TICKER, START_DATE)["close"].pct_change().dropna()
    ew_ret = equal_weight_returns(prices)

    params_path = (
        RESULTS_DIR / f"{'with_mask_' if apply_survivorship else ''}window_best_params.json"
    )
    windows_by_strategy = load_window_best_params(params_path, mode=MODE)
    names = list(windows_by_strategy.keys())
    print(
        f"loaded per-window best params for {len(names)} indicators, "
        f"{len(windows_by_strategy[names[0]])} windows each"
    )

    # --- Phase 1: walk-forward-optimized singles -> correlation matrix ---
    print("\ncomputing walk-forward-optimized single-indicator OOS return streams...")
    single_signal_builders = {
        name: walkforward_signal_builder([name], lambda sigs, n=name: sigs[n], windows_by_strategy)
        for name in names
    }
    single_returns, single_trades = universe_walkforward_combo_returns(
        prices,
        single_signal_builders,
        membership,
        mode=MODE,
        cost_bps=cost_bps,
    )
    corr = single_returns.corr()
    corr.to_csv(RESULTS_DIR / "indicator_return_correlation_optimized.csv")

    screen = screen_pairs_by_analytical_sharpe(single_returns, corr, n_sharpe=5, n_uplift=5)
    screen["pairs_table"].to_csv(RESULTS_DIR / "pair_screen_analytical.csv", index=False)

    print(
        f"analytical screen: {len(screen['selected_pairs'])} candidate pairs "
        f"(uplift>0, union of top-5 by sharpe_combo and top-5 by uplift)"
    )

    for a, b in screen["selected_pairs"]:
        print(f"  {a} + {b}")
    redundant_a, redundant_b = screen["most_redundant_pair"]

    print(
        f"most redundant pair (negative control): {redundant_a}+{redundant_b} "
        f"rho={corr.loc[redundant_a, redundant_b]:.2f}"
    )

    # --- Phase 2: combinations of walk-forward-optimized signals ---
    combo_specs = {}
    for a, b in screen["selected_pairs"]:
        combo_specs[f"AND_{a}+{b}"] = ([a, b], and_combine)
        combo_specs[f"OR_{a}+{b}"] = ([a, b], or_combine)

    combo_specs[f"AND_redundant_{redundant_a}+{redundant_b}"] = (
        [redundant_a, redundant_b],
        and_combine,
    )

    combo_specs.update(
        {
            "weighted_vote_all20": (names, weighted_vote),
            "regime_donchian_gated_by_adx": (
                ["donchian_breakout", "adx_trend"],
                lambda sigs: regime_filter_combine(sigs["donchian_breakout"], sigs["adx_trend"]),
            ),
        }
    )

    combo_signal_builders = {
        combo_name: walkforward_signal_builder(comp_names, combiner_fn, windows_by_strategy)
        for combo_name, (comp_names, combiner_fn) in combo_specs.items()
    }

    print("\ncomputing walk-forward-optimized combination OOS return streams...")
    combo_returns, combo_trades = universe_walkforward_combo_returns(
        prices,
        combo_signal_builders,
        membership,
        mode=MODE,
        cost_bps=cost_bps,
    )

    # --- Assemble comparison table: optimized singles + optimized combos + benchmarks ---
    rows = []
    returns_by_name = {}
    for name in single_returns.columns:
        ret = single_returns[name].dropna()
        returns_by_name[name] = ret
        rows.append(metrics_row(name, ret, spy_ret, ew_ret, single_trades[name]))
    for name in combo_returns.columns:
        ret = combo_returns[name].dropna()
        returns_by_name[name] = ret
        rows.append(metrics_row(name, ret, spy_ret, ew_ret, combo_trades[name]))

    ref_index = single_returns.index
    for label, ret in [("SPY_buy_and_hold", spy_ret), ("EW_basket_buy_and_hold", ew_ret)]:
        m = compute_all_metrics(ret.reindex(ref_index).dropna())
        rows.append(
            {
                "strategy": label,
                "avg_trades_per_ticker": np.nan,
                **m,
                "sharpe_ci_lower": np.nan,
                "sharpe_ci_upper": np.nan,
                "spy_alpha_annual_pct": np.nan,
                "spy_beta": np.nan,
                "spy_alpha_tstat": np.nan,
                "ew_alpha_annual_pct": np.nan,
                "ew_beta": np.nan,
                "ew_alpha_tstat": np.nan,
            }
        )

    results = pd.DataFrame(rows).sort_values("sharpe", ascending=False)

    # Deflated Sharpe ratio: corrects for having picked the best of len(returns_by_name)
    # single + combination candidates compared in this phase.
    is_strategy = results["strategy"].isin(returns_by_name)
    trial_var = annualized_sharpes_to_period_variance(results.loc[is_strategy, "sharpe"])
    n_trials = int(is_strategy.sum())
    results["deflated_sharpe_ratio"] = [
        deflated_sharpe_ratio(returns_by_name[s], n_trials, trial_var)["dsr"]
        if s in returns_by_name
        else np.nan
        for s in results["strategy"]
    ]

    out_path = RESULTS_DIR / "combination_results_optimized.csv"
    results.to_csv(out_path, index=False)
    print(f"\nSaved {len(results)} rows to {out_path}")
    print(
        f"Saved correlation matrix to {RESULTS_DIR / 'indicator_return_correlation_optimized.csv'}"
    )
    return results, corr


if __name__ == "__main__":
    run_optimized()
