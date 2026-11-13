"""Forecasting models. Each has fit(rows) and predict(rows) on frames from features.build.

The baselines need no fitting. The fitted models predict log demand, or log of demand over
the recent level, so that a series growing about 5% a year looks stationary to them.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Trees on a few thousand rows: OpenMP threads cost more than they save, and with another
# process busy on the machine a fit went from 0.8 s on one thread to 10 s on all of them.
ONE_THREAD = {"limits": 1, "user_api": "openmp"}

CALENDAR = [f"dow_{k}" for k in range(1, 7)] + [f"{f}{k}" for k in range(1, 5) for f in ("sin", "cos")] + \
    ["diwali", "after_diwali", "holi", "holiday", "lockdown"]
WEATHER = ["tmax", "tmean", "rain", "cooling"]
ANOMALY = ["tmax_vs_week", "tmean_vs_week", "cooling_vs_week", "holidays_in_level_week"]
LAGS = [f"lag{k}" for k in range(14)]


class Persistence:
    name = "persistence (last observed day)"
    requires = ["y_t"]

    def fit(self, rows):
        return self

    def predict(self, rows):
        return rows["y_t"].to_numpy()


class WeeklyNaive:
    name = "same weekday last week"
    requires = ["same_weekday_last_week"]

    def fit(self, rows):
        return self

    def predict(self, rows):
        return rows["same_weekday_last_week"].to_numpy()


class YearlyNaive:
    name = "same day last year, scaled by growth"
    requires = ["same_day_last_year", "level", "level_last_year"]

    def fit(self, rows):
        return self

    def predict(self, rows):
        return (rows["same_day_last_year"] * rows["level"] / rows["level_last_year"]).to_numpy()


class Regression:
    """log demand on trend, calendar and weather. No recent demand at all."""

    name = "regression: trend, calendar, weather"
    cols = ["years"] + CALENDAR + WEATHER
    requires = cols

    def fit(self, rows):
        self.m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(rows[self.cols], np.log(rows["y"]))
        return self

    def predict(self, rows):
        return np.exp(self.m.predict(rows[self.cols]))


class LevelRegression:
    """log(demand / recent level) on calendar, weather, weather change and recent days."""

    name = "regression on the recent level"
    cols = CALENDAR + WEATHER + ANOMALY + LAGS
    requires = cols + ["level"]

    def fit(self, rows):
        self.m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
            rows[self.cols], np.log(rows["y"] / rows["level"]))
        return self

    def predict(self, rows):
        return rows["level"].to_numpy() * np.exp(self.m.predict(rows[self.cols]))


class Boosting:
    """Gradient-boosted trees on the same target as LevelRegression."""

    name = "gradient boosting on the recent level"
    cols = CALENDAR + WEATHER + ANOMALY + LAGS + ["years"]
    requires = cols + ["level"]

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, rows):
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                               min_samples_leaf=20, l2_regularization=1.0,
                                               random_state=self.seed)
        with threadpool_limits(**ONE_THREAD):
            self.m.fit(rows[self.cols], np.log(rows["y"] / rows["level"]))
        return self

    def predict(self, rows):
        with threadpool_limits(**ONE_THREAD):
            return rows["level"].to_numpy() * np.exp(self.m.predict(rows[self.cols]))


class BoostingRaw:
    """The same trees on raw demand. Trees cannot predict above anything they have seen, so a
    growing series beats them; kept to show why the level matters."""

    name = "gradient boosting on raw demand (ablation)"
    cols = CALENDAR + WEATHER + ["years", "y_t", "same_weekday_last_week"]
    requires = cols

    def fit(self, rows):
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
        with threadpool_limits(**ONE_THREAD):
            self.m.fit(rows[self.cols], rows["y"])
        return self

    def predict(self, rows):
        with threadpool_limits(**ONE_THREAD):
            return self.m.predict(rows[self.cols])


ALL = [Persistence, WeeklyNaive, YearlyNaive, Regression, LevelRegression, Boosting, BoostingRaw]


def requires(model) -> list[str]:
    """Columns a model needs on a row to fit on it or predict it."""
    return list(model.requires)


def usable(rows: pd.DataFrame, model) -> pd.Series:
    return rows[requires(model) + ["y"]].notna().all(axis=1)
