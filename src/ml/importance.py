import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from config import RANDOM_SEED


def permutation_importances(model, X_test, y_test, feature_names, n_repeats: int = 10) -> pd.Series:
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=RANDOM_SEED, scoring="accuracy"
    )
    return pd.Series(result.importances_mean, index=feature_names).sort_values(ascending=False)


def shap_importances(tree_model, X_sample: pd.DataFrame) -> pd.Series:
    import shap

    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    return pd.Series(np.abs(shap_values).mean(axis=0), index=X_sample.columns).sort_values(
        ascending=False
    )
