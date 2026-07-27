# Quant Strategy Research: Technical Indicators, Combinations & ML on S&P 500

A walk-forward research harness that asks one question three different ways:
**does technical/cross-sectional signal on U.S. large-caps survive honest, out-of-sample,
multiple-testing-corrected scrutiny — and if so, is it alpha or just repackaged market beta?**

The project is organized as three escalating layers, each backtested walk-forward on the same
point-in-time S&P 500 universe:

1. **Indicators** — 20 classic technical indicators (trend/momentum/volatility/volume), each with
   its own parameter grid, re-optimized every walk-forward window.
2. **Combinations** — AND/OR/weighted-vote/regime-filter combinations of the best walk-forward
   indicator signals, screened analytically for uplift.
3. **Machine learning** — cross-sectional ranking of PCA-residualized (market/style-neutral) stock
   returns via logistic regression, LightGBM, XGBoost, and an equal-weight ensemble.

A fourth section (**Robustness**) then stress-tests all of the above: deflated Sharpe ratio
(multiple-testing correction), block-bootstrap Sharpe confidence intervals, and walk-forward
parameter stability.

## Result

The best *indicator* (`sma_crossover`, Sharpe 0.79) and the best *combination*
(`OR_sma_crossover+rsi_reversion`, Sharpe 0.80) look attractive, but ~half their Sharpe is just
SPY beta (0.42–0.44) picked up by trend-following, long-only positioning — their alpha t-stat
against SPY is only ~0.7, i.e. not statistically distinguishable from zero.

The **ML ensemble** (logistic + LightGBM + XGBoost, averaged) achieves a *comparable-or-better*
Sharpe (1.16) with SPY beta ≈ 0.00, a statistically significant alpha (t-stat 3.5), and a max
drawdown of −0.2% vs. −14% to −40% for the indicator/combo/benchmark strategies. That is the
project's central finding: cross-sectional PCA-residual ranking finds genuine, market-neutral
idiosyncratic skill that price-pattern indicators mostly don't.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # adjust START_DATE / END_DATE / COST_BPS if needed
```

Requires Python 3.11 (pinned in `pyproject.toml`; `TA-Lib` and `vectorbt` need it). `TA-Lib`'s C
library must be installed separately on your system before `pip install` (e.g. `brew install
ta-lib` on macOS).

### Running the pipeline

```bash
cd src
python run_indicators.py      # layer 1: indicators (~few min, 20 indicators x 2 modes x 666 tickers)
python run_combinations.py    # layer 2: combinations (needs layer 1's window_best_params.json)
python run_ml.py               # layer 3: ML (independent of layers 1-2)
```

Each script prints progress and writes its results to `results/`. Price data and the S&P 500
membership history are cached under `data_cache/` after the first run (fetched via `yfinance` and
Wikipedia respectively), so re-runs are fast and don't hit the network.

## Data & universe

- **Prices**: daily OHLCV from `yfinance`, cached as parquet per ticker (`src/data/loader.py`).
  Tickers with implausible single-day moves (>1000%, bad vendor data) are dropped automatically.
- **Universe**: reconstructed *point-in-time* S&P 500 membership from Wikipedia's current
  constituent list plus its full historical addition/removal log (`src/data/universe.py`), not
  just "whoever is in the index today." A daily membership mask is applied everywhere so a
  strategy can never hold a stock before it actually joined the index or after it left —
  eliminating survivorship bias.
- **Costs**: 5 bps per trade (`COST_BPS`), applied on every position change via
  `vectorbt.Portfolio.from_orders`.
- **Benchmarks**: SPY buy-and-hold and an equal-weight buy-and-hold basket of the full universe.

## Methodology

### Walk-forward framework (`src/walkforward/core.py`)

All three layers share the same sliding walk-forward scheme: `TRAIN_DAYS=252` (~1y) to fit/select,
`TEST_DAYS=63` (~1 quarter) held out, rolled forward across the full 2008–2026 history. The ML
layer additionally purges/embargoes 1 and 7 days around each split boundary
(`purgedcv.WalkForwardSplit`) to prevent the 5-day-forward label from leaking across the train/test
boundary.

### Layer 1 — Indicators (`src/run_indicators.py`, `src/indicators/`)

20 indicators across 4 families (trend, momentum, volatility, volume — see
`src/indicators/registry.py`), each with a small parameter grid (3–12 combos). For every
walk-forward window, every parameter combo is backtested in-sample and the best by Sharpe is
selected and applied strictly out-of-sample in the following test window — repeated for both
`long_only` and `long_short` position modes.

### Layer 2 — Combinations (`src/run_combinations.py`, `src/combine/`)

Takes each indicator's *walk-forward-optimized* (not fixed-parameter) OOS signal stream, screens
all pairs analytically by combined Sharpe uplift, and backtests the most promising pairs plus a
20-way weighted vote and a Donchian-gated-by-ADX regime filter, using AND / OR / weighted-vote /
regime-filter combiners (`src/combine/combiners.py`).

### Layer 3 — Machine learning (`src/run_ml.py`, `src/ml/`)

Rather than predicting raw returns, the ML layer predicts **PCA-residualized** returns: daily
returns are vol-normalized, a rolling PCA (10 components, refit every quarter, market/style
factors) is fit strictly in-sample, and the model targets the *residual* (idiosyncratic) forward
5-day return — i.e., stock-picking skill with the market/sector wash already removed
(`src/ml/factors.py`). Labels are cross-sectional quantiles of that residual (top/bottom 20% =
long/short, middle 60% = flat), which keeps the model's implicit "sit out when unclear" behavior —
this turned out to matter far more than expected (see Limitations).

29 features per stock-day (trend/momentum/volatility/volume indicators + cross-sectional rank
transforms of 8 of them, `src/ml/features.py`) feed three classifiers — logistic regression,
LightGBM, XGBoost (`src/ml/models.py`) — trained independently per walk-forward window, plus an
equal-weight ensemble of their {-1, 0, +1} predictions.

### Robustness (`src/stats/multiple_testing.py`, `src/stats/stability.py`)

- **Deflated Sharpe Ratio** (Bailey & López de Prado): corrects each candidate's Sharpe for having
  picked the best of *N* comparable trials, using the cross-strategy Sharpe variance as the "luck"
  benchmark. Computed *within* each homogeneous trial family (indicators split by long_only vs.
  long_short, since those have systematically different Sharpe distributions — pooling them would
  overstate the multiple-testing penalty).
- **Block-bootstrap Sharpe CI**: 1000 resamples, 20-day blocks (preserves serial correlation),
  95% CI.
- **Parameter stability**: for indicators only (the only layer with an explicit walk-forward
  parameter grid) — `plateau_fraction` (share of the grid within 10% of the window's best,
  averaged across windows: low = the winner is an isolated spike) and `param_rank_stability`
  (Spearman correlation of the full parameter ranking between consecutive windows: low = the
  "best" parameter is noise, not a persistent effect).

## Key results

*(from the latest run; see `results/*.csv` for full detail — numbers have small run-to-run
variance from LightGBM/XGBoost's internal multi-threaded non-determinism)*

### Indicators (long_only, top 5 of 20)

| indicator | Sharpe | 95% CI | SPY beta | SPY alpha (t-stat) | DSR |
|---|---|---|---|---|---|
| sma_crossover | 0.79 | [0.42, 1.23] | 0.44 | 1.06%/yr (t=0.72) | 0.96 |
| ema_crossover | 0.76 | [0.37, 1.17] | 0.42 | 1.01%/yr | 0.95 |
| keltner_breakout | 0.75 | [0.40, 1.19] | 0.41 | 1.03%/yr | 0.94 |
| atr_breakout | 0.69 | [0.34, 1.11] | 0.40 | 0.42%/yr | 0.91 |
| donchian_breakout | 0.67 | [0.30, 1.10] | 0.42 | 0.08%/yr | 0.89 |

`long_short` mode is uniformly poor here (19/20 indicators at Sharpe ≤ 0.25, most solidly
negative) — shorting on these same signals does not work in this universe/cost setting.

Benchmarks: SPY buy-and-hold Sharpe 0.87, equal-weight basket buy-and-hold Sharpe 1.01.

### Combinations (top 3 of 45)

| strategy | Sharpe | SPY beta | DSR |
|---|---|---|---|
| OR_sma_crossover+rsi_reversion | 0.80 | 0.43 | 0.96 |
| sma_crossover (single, re-confirmed) | 0.80 | 0.44 | 0.96 |
| OR_sma_crossover+mfi_reversion | 0.78 | 0.43 | 0.96 |

Combining indicators buys almost nothing over the best single one here — the OR-combination's
uplift over plain `sma_crossover` is within noise.

### Machine learning

| model | Sharpe | 95% CI | breadth | SPY beta | SPY alpha (t-stat) | max DD | DSR |
|---|---|---|---|---|---|---|---|
| **ensemble** | **1.16** | **[0.65, 1.47]** | **60%** | **0.004** | **0.15%/yr (t=3.53)** | **−0.2%** | 0.9999* |
| lightgbm | 0.97 | [0.41, 1.31] | 56% | 0.006 | 0.20%/yr (t=2.73) | −0.4% | 0.9999* |
| xgboost | 0.83 | [0.39, 1.25] | 42% | 0.002 | 0.07%/yr (t=2.44) | −0.3% | 0.997* |
| logistic | 0.80 | [0.29, 1.16] | 36% | 0.004 | 0.19%/yr (t=2.41) | −0.7% | 0.998* |

\* ML's `n_trials=4` (the four rows above) is a **lower bound** — several other feature/objective
variants were tried and rejected during development (see Limitations) but never persisted as
"official" candidates, so the true DSR is somewhat below what's shown.

## The central finding

Compare `sma_crossover` (best indicator) to `ml_ensemble`:

- **Sharpe**: 0.79 vs. 1.16 — the ML ensemble wins outright, not just on a technicality.
- **SPY alpha t-stat**: 0.72 vs. 3.53 — the indicator's "edge" is statistically indistinguishable
  from noise once you back out its 0.44 SPY beta; the ensemble's is not.
- **Max drawdown**: −14% vs. −0.2% — the indicator just rides (and gets whipsawed by) the market;
  the ensemble is genuinely market-neutral.

In short: naive technical indicators here are mostly a slightly-defensive way to hold the market
(high beta, insignificant residual alpha), while cross-sectional PCA-residual ranking finds a
smaller but real, statistically robust, market-neutral effect.

## Limitations & honest caveats

- **DSR is a lower-bound correction, not a magic p-value.** It only counts trials that were
  persisted as candidate rows in `results/*.csv`. The ML section in particular explored and
  rejected several more ideas this session (raw-return regression targets + top/bottom-quantile
  portfolio construction, residual-momentum features, LightGBM `lambdarank`, longer/reweighted
  training windows) that all failed empirically (see git history / commit messages) and aren't
  counted in `n_trials=4` — the true multiple-testing-adjusted confidence in the ensemble is
  somewhat lower than the 0.9999 shown.
- **A forced daily cross-sectional quantile split reliably breaks market-neutrality.** Every time
  we tried converting a *continuous* model score into positions via a fixed top/bottom-N% quantile
  every day (attempted for both a regression target and for `lambdarank`), SPY beta jumped to
  0.20+ — because on strongly trending days, forcing a full quota picks up the market-wide trend
  rather than idiosyncratic skill. The classifiers' native {-1, 0, +1} predictions avoid this by
  construction (they can "abstain" on any given day); this is why the final pipeline uses
  classification + hard-label ensembling rather than a scored ranking model.
- **Long-only survivorship bias is handled; short-side borrow costs/availability are not.** The
  `long_short` mode's poor results and the combination layer's OR/AND logic assume shorts are
  always executable at the same 5bps cost as longs, which is optimistic for small/mid-caps.
  `APPLY_SURVIVORSHIP=True` does correctly prevent trading a stock before/after its actual index
  membership window.
- **Costs are a flat 5bps regardless of turnover.** Some combination strategies (e.g. the 20-way
  weighted vote) have materially higher average trade counts per ticker; a more realistic
  cost/liquidity model would penalize them more than shown here.
- **The 2008–2026 sample includes both the GFC and a long bull market.** Walk-forward evaluation
  reduces (doesn't eliminate) regime-dependence; the earlier ML experiments found evidence of
  genuine factor/parameter decay (a longer 504-day training window performed *worse* than 252
  days), suggesting these effects are not static across the sample.

## Project structure

```
src/
  config.py              # all tunable parameters (dates, costs, walk-forward windows, ML hparams)
  data/                  # price loading (yfinance) + point-in-time S&P 500 universe
  indicators/            # indicator library + registry (name -> fn, param_grid, family)
  walkforward/core.py    # generic walk-forward parameter search engine (layer 1)
  combine/               # signal combiners (AND/OR/vote/regime) + pairwise screening (layer 2)
  ml/                    # features, PCA-residual labels, models, CV, importance (layer 3)
  backtest/              # vectorbt-based signal backtesting + performance metrics
  stats/                 # benchmark alpha/beta, deflated Sharpe, bootstrap CI, stability metrics
  run_indicators.py      # layer 1 entry point
  run_combinations.py    # layer 2 entry point
  run_ml.py              # layer 3 entry point
results/                 # CSV/JSON outputs of all three layers (regenerated by the scripts above)
notebooks/                # ad hoc data exploration
```
