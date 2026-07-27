import pandas as pd

from config import LABEL_LOWER_Q, LABEL_UPPER_Q


def cross_sectional_quantile_labels(
    panel_labels: pd.DataFrame, upper_q: float = LABEL_UPPER_Q, lower_q: float = LABEL_LOWER_Q
) -> pd.DataFrame:
    out = panel_labels.copy()
    ranks = out.groupby("date")["fwd_return"].rank(pct=True)
    out["quantile_rank"] = ranks
    out["label"] = 0
    out.loc[ranks >= upper_q, "label"] = 1
    out.loc[ranks <= lower_q, "label"] = -1
    return out
