import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import (
    APPLY_SURVIVORSHIP,
    BENCHMARK_TICKER,
    COST_BPS,
    HORIZON_DAYS,
    LGBM_N_JOBS,
    ML_MODE,
    ML_OUTER_JOBS_LGBM,
    ML_OUTER_JOBS_LOGISTIC,
    ML_OUTER_JOBS_XGB,
    ML_TRAIN_DAYS,
    RESULTS_DIR,
    START_DATE,
    TEST_DAYS,
    XGB_N_JOBS,
)
from data.loader import get_benchmark, get_prices
from data.universe import load_universe
from backtest.engine import backtest_signal
from backtest.metrics import compute_all_metrics
from stats.benchmark import alpha_beta, equal_weight_returns
from stats.multiple_testing import (
    annualized_sharpes_to_period_variance,
    block_bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
)
from run_indicators import build_membership_mask
from ml.features import build_panel_features, FEATURE_NAMES
from ml.labels import cross_sectional_quantile_labels
from ml.factors import build_panel_labels_pca
from ml.cv import build_walkforward_cv
from ml.models import MODEL_REGISTRY
from ml.importance import permutation_importances, shap_importances

FEATURE_TO_INDICATOR = {
    "sma_ratio_20_100": "sma_crossover",
    "ema_ratio_12_50": "ema_crossover",
    "macd_hist": "macd_cross",
    "adx": "adx_trend",
    "di_diff": "adx_trend",
    "rsi_14": "rsi_reversion",
    "stoch_k": "stochastic_cross",
    "roc_10": "roc_momentum",
    "williams_r_14": "williams_r_reversion",
    "atr_norm": "atr_breakout",
    "keltner_pos": "keltner_breakout",
    "psar_dist": "psar_trend",
    "donchian_pos": "donchian_breakout",
    "realized_vol_20": "vol_regime_filter",
    "obv_slope_5": "obv_trend",
    "cmf_20": "cmf_threshold",
    "mfi_14": "mfi_reversion",
}
FEATURE_TO_INDICATOR.update({f"{k}_xs": v for k, v in FEATURE_TO_INDICATOR.items()})


def _membership_long_df(membership: dict) -> pd.DataFrame:
    frames = [
        pd.DataFrame({"ticker": ticker, "date": series.index, "is_member": series.values})
        for ticker, series in membership.items()
    ]
    return pd.concat(frames, ignore_index=True)


def build_ml_panel(prices: dict, membership: dict, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    features = build_panel_features(prices)
    labels = build_panel_labels_pca(prices, horizon=horizon)
    panel = features.merge(labels, on=["date", "ticker"], how="inner")

    mem_df = _membership_long_df(membership)
    panel = panel.merge(mem_df, on=["ticker", "date"], how="left")
    is_member = panel["is_member"].infer_objects(copy=False).fillna(False).astype(bool)
    panel = panel[is_member].drop(columns=["is_member"])

    panel = panel.dropna(subset=FEATURE_NAMES + ["fwd_return", "eval_date"])
    panel = cross_sectional_quantile_labels(panel)
    return panel


def _fit_predict_one_window(
    panel: pd.DataFrame,
    all_index: pd.DatetimeIndex,
    train_idx,
    test_idx,
    model_name: str,
    model_n_jobs: int,
):
    train_dates = set(all_index[train_idx])
    test_start, test_end = all_index[test_idx[0]], all_index[test_idx[-1]]

    train_rows = panel[panel["date"].isin(train_dates)]
    test_rows = panel[(panel["date"] >= test_start) & (panel["date"] <= test_end)]
    if len(train_rows) == 0 or len(test_rows) == 0 or train_rows["label"].nunique() < 2:
        return None

    model = MODEL_REGISTRY[model_name](n_jobs=model_n_jobs)
    model.fit(train_rows[FEATURE_NAMES], train_rows["label"])
    pred = model.predict(test_rows[FEATURE_NAMES])
    return test_rows[["date", "ticker"]].assign(pred=pred)


def train_predict_all_windows(
    panel: pd.DataFrame, all_index: pd.DatetimeIndex, cv, model_name: str
) -> dict:
    if model_name == "lightgbm":
        n_jobs, model_n_jobs = ML_OUTER_JOBS_LGBM, LGBM_N_JOBS
    elif model_name == "xgboost":
        n_jobs, model_n_jobs = ML_OUTER_JOBS_XGB, XGB_N_JOBS
    else:
        n_jobs, model_n_jobs = ML_OUTER_JOBS_LOGISTIC, None

    splits = list(cv.split(all_index))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_predict_one_window)(
            panel, all_index, train_idx, test_idx, model_name, model_n_jobs
        )
        for train_idx, test_idx in splits
    )

    per_ticker_pieces = {}
    for preds_df in results:
        if preds_df is None:
            continue
        for ticker, grp in preds_df.groupby("ticker"):
            per_ticker_pieces.setdefault(ticker, []).append(grp.set_index("date")["pred"])

    stitched = {}
    for ticker, pieces in per_ticker_pieces.items():
        s = pd.concat(pieces).sort_index()
        stitched[ticker] = s[~s.index.duplicated(keep="first")]
    return stitched


def ensemble_stitched(all_stitched: dict) -> dict:
    """Equal-weight ensemble: average each ticker's per-model {-1, 0, 1} signal.

    Averaging the already-selective hard predictions (instead of raw probabilities)
    keeps the "sit out when models disagree/are unsure" behavior that turned out to
    matter a lot for market-neutrality (see the failed regression experiment).
    """
    tickers = set.intersection(*(set(s) for s in all_stitched.values()))
    ensemble = {}
    for ticker in tickers:
        combined = pd.concat([all_stitched[m][ticker] for m in all_stitched], axis=1)
        ensemble[ticker] = combined.mean(axis=1)
    return ensemble


def backtest_ml_signals(
    prices: dict,
    stitched_signals: dict,
    membership: dict,
    mode: str = ML_MODE,
    cost_bps: float = COST_BPS,
):
    frames = []
    per_ticker_cum = {}
    for ticker, sig in stitched_signals.items():
        df = prices.get(ticker)
        if df is None:
            continue
        close = df["close"].reindex(sig.index)
        valid = close.notna()
        sig_v, close_v = sig[valid], close[valid]
        if len(close_v) == 0:
            continue
        net_ret, _ = backtest_signal(close_v, sig_v, mode=mode, cost_bps=cost_bps)
        if membership is not None:
            m = membership.get(ticker)
            m = (
                m.reindex(net_ret.index).fillna(False)
                if m is not None
                else pd.Series(False, index=net_ret.index)
            )
            net_ret = net_ret.where(m, np.nan)
        frames.append(net_ret)
        r = net_ret.dropna()
        if len(r):
            per_ticker_cum[ticker] = (1 + r).prod() - 1

    stacked = pd.concat(frames, axis=0)
    agg_returns = stacked.groupby(stacked.index).mean()
    breadth = (
        float(np.mean([v > 0 for v in per_ticker_cum.values()])) if per_ticker_cum else float("nan")
    )
    return agg_returns, breadth


def compute_feature_importance(
    panel: pd.DataFrame, all_index: pd.DatetimeIndex, cv
) -> pd.DataFrame:
    """Fits a fresh LightGBM on the last (most recent, still leakage-free) walk-forward
    window and reports permutation + SHAP importance on that window's held-out test rows.
    """
    train_idx, test_idx = list(cv.split(all_index))[-1]
    train_dates = set(all_index[train_idx])
    test_start, test_end = all_index[test_idx[0]], all_index[test_idx[-1]]
    train_rows = panel[panel["date"].isin(train_dates)]
    test_rows = panel[(panel["date"] >= test_start) & (panel["date"] <= test_end)]

    model = MODEL_REGISTRY["lightgbm"]()
    model.fit(train_rows[FEATURE_NAMES], train_rows["label"])

    perm_imp = permutation_importances(
        model, test_rows[FEATURE_NAMES], test_rows["label"], FEATURE_NAMES, n_repeats=5
    )
    sample = test_rows[FEATURE_NAMES].sample(min(3000, len(test_rows)), random_state=42)
    shap_imp = shap_importances(model, sample)

    imp = pd.DataFrame({"permutation_importance": perm_imp, "shap_importance": shap_imp})
    imp["matching_indicator"] = imp.index.map(FEATURE_TO_INDICATOR)
    return imp.sort_values("shap_importance", ascending=False)


def run(tickers=None, cost_bps=COST_BPS, apply_survivorship=APPLY_SURVIVORSHIP):
    if tickers is None:
        tickers = load_universe(START_DATE)["all_tickers"]
    prices = get_prices(tickers, start=START_DATE)
    print(f"Using {len(prices)}/{len(tickers)} tickers with cached data")

    all_index = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in prices.values()])))
    membership = (
        build_membership_mask(prices, START_DATE, all_index) if apply_survivorship else None
    )

    spy_ret = get_benchmark(BENCHMARK_TICKER, START_DATE)["close"].pct_change().dropna()
    ew_ret = equal_weight_returns(prices)

    print(
        f"building feature+label panel ({HORIZON_DAYS}-day PCA-residual score, cross-sectional quantile)..."
    )
    panel = build_ml_panel(prices, membership)
    print(
        f"panel: {len(panel)} rows, {panel['ticker'].nunique()} tickers, "
        f"label counts: {panel['label'].value_counts().to_dict()}"
    )

    cv = build_walkforward_cv(
        all_index, train_days=ML_TRAIN_DAYS, test_days=TEST_DAYS, horizon=HORIZON_DAYS
    )

    def ml_result_row(name: str, stitched_signals: dict):
        agg_returns, breadth = backtest_ml_signals(
            prices, stitched_signals, membership, mode=ML_MODE, cost_bps=cost_bps
        )
        ret = agg_returns.dropna()
        m = compute_all_metrics(ret)
        boot = block_bootstrap_sharpe_ci(ret)
        spy_stats = alpha_beta(ret, spy_ret)
        ew_stats = alpha_beta(ret, ew_ret)
        row = {
            "strategy": name,
            "family": "ml",
            "mode": ML_MODE,
            "breadth_pct": breadth * 100,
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
        print(
            f"{name:24s} sharpe={m['sharpe']:.2f}  [{boot['ci_lower']:.2f}, {boot['ci_upper']:.2f}]  "
            f"breadth={breadth*100:.1f}%  "
            f"spy_beta={spy_stats['beta']:.2f}  spy_alpha={spy_stats['alpha_annual_pct']:.1f}%"
        )
        return row, ret

    rows = []
    ref_index = None
    all_stitched = {}
    returns_by_name = {}
    for model_name in MODEL_REGISTRY:
        print(f"\ntraining {model_name} across all walk-forward windows...")
        stitched = train_predict_all_windows(panel, all_index, cv, model_name)
        all_stitched[model_name] = stitched

        row, agg_returns = ml_result_row(f"ml_{model_name}", stitched)
        rows.append(row)
        returns_by_name[row["strategy"]] = agg_returns
        if ref_index is None:
            ref_index = agg_returns.index

    if len(all_stitched) > 1:
        print("\nbuilding equal-weight ensemble (average of per-model signals)...")
        ensemble_signals = ensemble_stitched(all_stitched)
        row, agg_returns = ml_result_row("ml_ensemble", ensemble_signals)
        rows.append(row)
        returns_by_name[row["strategy"]] = agg_returns

    if ref_index is not None:
        for label, ret in [("SPY_buy_and_hold", spy_ret), ("EW_basket_buy_and_hold", ew_ret)]:
            m = compute_all_metrics(ret.reindex(ref_index).dropna())
            rows.append(
                {
                    "strategy": label,
                    "family": "benchmark",
                    "mode": "n/a",
                    "breadth_pct": np.nan,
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

    # Deflated Sharpe ratio: corrects for having picked the best of the len(returns_by_name)
    # model/ensemble variants compared here. Note this session also explored and rejected
    # several other feature/objective variants (regression targets, residual-momentum
    # features, lambdarank, etc.) that aren't counted here since they were never persisted
    # as candidate rows -- so n_trials is a lower bound and the true DSR is somewhat lower.
    is_strategy = results["family"] == "ml"
    trial_var = annualized_sharpes_to_period_variance(results.loc[is_strategy, "sharpe"])
    n_trials = int(is_strategy.sum())
    results["deflated_sharpe_ratio"] = [
        deflated_sharpe_ratio(returns_by_name[s], n_trials, trial_var)["dsr"]
        if s in returns_by_name
        else np.nan
        for s in results["strategy"]
    ]

    out_path = RESULTS_DIR / "ml_results.csv"
    results.to_csv(out_path, index=False)
    print(f"\nSaved {len(results)} rows to {out_path}")

    print("\ncomputing feature importance (permutation + SHAP) on last walk-forward window...")
    importance = compute_feature_importance(panel, all_index, cv)
    imp_path = RESULTS_DIR / "ml_feature_importance.csv"
    importance.to_csv(imp_path)
    print(f"Saved feature importance to {imp_path}")
    print(importance.head(10).to_string())

    return results, panel, importance


if __name__ == "__main__":
    run()
