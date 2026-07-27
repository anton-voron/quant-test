import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    LGBM_COLSAMPLE_BYTREE, LGBM_LEARNING_RATE, LGBM_MAX_DEPTH, LGBM_MIN_CHILD_SAMPLES,
    LGBM_N_ESTIMATORS, LGBM_NUM_LEAVES, LGBM_REG_LAMBDA, LGBM_SUBSAMPLE, LGBM_SUBSAMPLE_FREQ,
    LOGISTIC_C, RANDOM_SEED,
    XGB_COLSAMPLE_BYTREE, XGB_LEARNING_RATE, XGB_MAX_DEPTH, XGB_MIN_CHILD_WEIGHT,
    XGB_N_ESTIMATORS, XGB_REG_LAMBDA, XGB_SUBSAMPLE,
)


def build_logistic(n_jobs: int = None) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=LOGISTIC_C, random_state=RANDOM_SEED)),
    ])


def build_lightgbm(n_jobs: int = -1) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=LGBM_N_ESTIMATORS,
        max_depth=LGBM_MAX_DEPTH,
        num_leaves=LGBM_NUM_LEAVES,
        learning_rate=LGBM_LEARNING_RATE,
        subsample=LGBM_SUBSAMPLE,
        subsample_freq=LGBM_SUBSAMPLE_FREQ,  # subsample is a no-op without this
        colsample_bytree=LGBM_COLSAMPLE_BYTREE,
        reg_lambda=LGBM_REG_LAMBDA,
        min_child_samples=LGBM_MIN_CHILD_SAMPLES,
        n_jobs=n_jobs,
        random_state=RANDOM_SEED,
        verbosity=-1,
    )


class _TernaryXGBClassifier:

    def __init__(self, **kwargs):
        self._model = xgb.XGBClassifier(**kwargs)

    def fit(self, X, y):
        self._model.fit(X, y + 1)
        return self

    def predict(self, X):
        return self._model.predict(X) - 1


def build_xgboost(n_jobs: int = -1) -> _TernaryXGBClassifier:
    return _TernaryXGBClassifier(
        n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        subsample=XGB_SUBSAMPLE,
        colsample_bytree=XGB_COLSAMPLE_BYTREE,
        reg_lambda=XGB_REG_LAMBDA,
        min_child_weight=XGB_MIN_CHILD_WEIGHT,
        n_jobs=n_jobs,
        random_state=RANDOM_SEED,
    )


MODEL_REGISTRY = {
    "logistic": build_logistic,
    "lightgbm": build_lightgbm,
    "xgboost": build_xgboost,
}
