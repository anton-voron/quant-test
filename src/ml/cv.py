import pandas as pd
from purgedcv import WalkForwardSplit

from config import EMBARGO_DAYS, PURGE_DAYS


def build_walkforward_cv(
    all_index: pd.DatetimeIndex,
    train_days: int,
    test_days: int,
    horizon: int,
    purge_days: int = PURGE_DAYS,
    embargo_days: int = EMBARGO_DAYS,
) -> WalkForwardSplit:
    times = pd.Series(all_index)
    eval_times = times.shift(-horizon)
    eval_times = eval_times.fillna(times.iloc[-1] + pd.Timedelta(days=horizon * 3))
    n_splits = (len(all_index) - train_days) // test_days
    return WalkForwardSplit(
        n_splits=n_splits,
        test_size=test_days,
        train_size=train_days,
        window="sliding",
        prediction_times=times,
        evaluation_times=eval_times,
        purge_horizon=pd.Timedelta(days=purge_days),
        embargo=pd.Timedelta(days=embargo_days),
    )
