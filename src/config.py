import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data_cache"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", ROOT_DIR / "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = os.getenv("START_DATE", "2008-01-01")
END_DATE = os.getenv("END_DATE") or None
COST_BPS = float(os.getenv("COST_BPS", "5"))

BENCHMARK_TICKER = "SPY"
TRADING_DAYS_YEAR = 252
RANDOM_SEED = 42

# --- walk-forward windows (indicators, combinations, ML all share these) ---
TRAIN_DAYS = 252
TEST_DAYS = 63
APPLY_SURVIVORSHIP = True
MODE = "long_only"
ML_MODE = "long_only"

# --- ML: purge/embargo (purgedcv.WalkForwardSplit) ---
PURGE_DAYS = 1
EMBARGO_DAYS = 7

# --- ML: model training window (separate from indicators'/PCA's TRAIN_DAYS above, so
ML_TRAIN_DAYS = 252

# --- ML: primary target (plain n-day forward return, cross-sectional quantile) ---
HORIZON_DAYS = 5
LABEL_UPPER_Q = 0.8       # cross-sectional quantile above which label = +1
LABEL_LOWER_Q = 0.2       # cross-sectional quantile below which label = -1

# --- ML: vol-normalization + PCA factor residualization ---
VOL_NORM_SPAN = 100       # EWM span for trailing daily-return volatility (features + PCA input)
PCA_N_COMPONENTS = 10     # top-K PCA factors (market + sector/style) stripped out before ranking


# --- ML: model hyperparameters ---
LOGISTIC_C = 1.0
LGBM_N_ESTIMATORS = 400
LGBM_MAX_DEPTH = 6
LGBM_NUM_LEAVES = 63
LGBM_LEARNING_RATE = 0.03
LGBM_SUBSAMPLE = 0.8
LGBM_SUBSAMPLE_FREQ = 1   # subsample is a no-op in LightGBM unless freq >= 1
LGBM_COLSAMPLE_BYTREE = 0.8
LGBM_REG_LAMBDA = 1.0
LGBM_MIN_CHILD_SAMPLES = 50

XGB_N_ESTIMATORS = 400
XGB_MAX_DEPTH = 6
XGB_LEARNING_RATE = 0.03
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_REG_LAMBDA = 1.0
XGB_MIN_CHILD_WEIGHT = 50

# --- parallelism ---
FEATURE_BUILD_N_JOBS = -1        # per-ticker feature building: independent, no internal threading
ML_OUTER_JOBS_LOGISTIC = -1      # logistic fits are cheap and single-threaded, so parallelize freely
ML_OUTER_JOBS_LGBM = 4           # parallel windows for lightgbm...
LGBM_N_JOBS = 2                  # ...each capped to a few threads so 4*2=8 stays under the 10 cores
ML_OUTER_JOBS_XGB = 4            # same budget as lightgbm (trained sequentially, never concurrently)
XGB_N_JOBS = 2
