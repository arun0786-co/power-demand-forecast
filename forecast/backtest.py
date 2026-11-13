"""Rolling-origin backtest.

Every `refit` days a model is trained on all target days up to that date, then used for the
forecasts made from origins in the following `refit` days. A forecast for day d at horizon h
is made at the end of day d - h. All models are scored on the same test days: those where
every model has the inputs it needs.
"""

import numpy as np
import pandas as pd
from scipy import stats

from . import features, models


def backtest(df: pd.DataFrame, h: int, model_classes, test_start: str, test_end: str,
             refit: int = 30, weather: str = "oracle") -> pd.DataFrame:
    rows = features.build(df, h, weather)
    origins = pd.date_range(test_start, test_end, freq="D") - pd.Timedelta(days=h)
    targets = origins + pd.Timedelta(days=h)
    preds = {}
    for cls in model_classes:
        m = cls()
        out = pd.Series(np.nan, index=targets)
        for i in range(0, len(origins), refit):
            fit_date = origins[i]
            train = rows.loc[:fit_date]
            train = train[models.usable(train, m)]
            m.fit(train)
            block = rows.loc[targets[i: i + refit]]
            ok = models.usable(block.assign(y=0.0), m)
            if ok.any():
                out.loc[block.index[ok]] = m.predict(block[ok])
        preds[cls.name] = out
    result = pd.DataFrame(preds)
    result.insert(0, "actual", rows.loc[targets, "y"])
    return result.dropna()


def scores(result: pd.DataFrame, reference: str) -> pd.DataFrame:
    y = result["actual"]
    out = []
    ref_mae = (result[reference] - y).abs().mean()
    for name in result.columns[1:]:
        e = result[name] - y
        out.append({"model": name, "MAPE %": 100 * (e.abs() / y).mean(), "MAE (MU)": e.abs().mean(),
                    "RMSE (MU)": float(np.sqrt((e**2).mean())), "MAE / reference": e.abs().mean() / ref_mae,
                    "bias (MU)": e.mean()})
    return pd.DataFrame(out).set_index("model")


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Test of equal accuracy under absolute error. Negative statistic: model 1 is better.
    Newey-West variance with h - 1 lags, and the Harvey, Leybourne and Newbold (1997)
    small-sample correction; p-value from Student's t with n - 1 degrees of freedom."""
    d = np.abs(e1) - np.abs(e2)
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for lag in range(1, h):
        var += 2 * (1 - lag / h) * (dc[lag:] @ dc[:-lag]) / n
    dm = d.mean() / np.sqrt(var / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(dm), float(2 * stats.t.sf(abs(dm), n - 1))


def interval_coverage(errors_train: np.ndarray, actual: np.ndarray, pred: np.ndarray,
                      level: float = 0.9) -> float:
    """Share of test days inside pred times the empirical quantiles of past relative errors."""
    rel = errors_train
    lo, hi = np.quantile(rel, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(np.mean((actual >= pred * (1 + lo)) & (actual <= pred * (1 + hi))))
