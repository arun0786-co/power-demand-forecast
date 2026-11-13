import numpy as np
import pandas as pd
import pytest
from scipy import stats

from forecast import backtest, features, models


def synthetic(days=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=days, freq="D")
    t = np.arange(days)
    temp = 28 + 6 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 1, days)
    y = 3000 * np.exp(0.05 * t / 365.25) * (1 + 0.02 * (idx.day_of_week < 5)) + 20 * np.maximum(temp - 24, 0)
    y = y + rng.normal(0, 20, days)
    return pd.DataFrame({"energy": y, "peak": y * 50, "tmax": temp + 5, "tmean": temp,
                         "rain": rng.exponential(2, days)}, index=idx)


@pytest.mark.parametrize("h", [1, 7])
@pytest.mark.parametrize("weather", ["oracle", "known"])
def test_no_feature_uses_demand_from_after_the_origin(h, weather):
    df = synthetic()
    d0 = df.index[500]
    changed = df.copy()
    changed.loc[d0:, "energy"] *= 3
    a = features.build(df, h, weather).drop(columns="y")
    b = features.build(changed, h, weather).drop(columns="y")
    before = a.index < d0 + pd.Timedelta(days=h)  # rows whose origin is before d0
    pd.testing.assert_frame_equal(a[before], b[before])
    assert not a[~before].equals(b[~before])


@pytest.mark.parametrize("h", [1, 7])
def test_known_weather_is_only_past_weather(h):
    df = synthetic()
    d0 = df.index[500]
    changed = df.copy()
    changed.loc[d0:, ["tmax", "tmean"]] += 10
    a = features.build(df, h, "known").drop(columns="y")
    b = features.build(changed, h, "known").drop(columns="y")
    before = a.index < d0 + pd.Timedelta(days=h)
    pd.testing.assert_frame_equal(a[before], b[before])
    # oracle weather does see the target day's weather
    o1, o2 = features.build(df, h, "oracle"), features.build(changed, h, "oracle")
    assert o1.loc[d0, "tmean"] != o2.loc[d0, "tmean"]


def test_baselines_by_hand():
    df = synthetic()
    rows = features.build(df, 1)
    d = df.index[400]
    r = rows.loc[[d]]
    y = df["energy"]
    assert models.Persistence().predict(r)[0] == y.iloc[399]
    assert models.WeeklyNaive().predict(r)[0] == y.iloc[393]
    level_now = y.iloc[393:400].mean()
    level_then = y.iloc[393 - 364:400 - 364].mean()
    assert models.YearlyNaive().predict(r)[0] == pytest.approx(y.iloc[400 - 364] * level_now / level_then)


def test_holiday_flags():
    idx = pd.to_datetime(["2024-10-31", "2024-11-01", "2024-03-25", "2024-06-01"])
    f = features.holiday_flags(idx)
    assert f["diwali"].tolist() == [1, 0, 0, 0]
    assert f["after_diwali"].tolist() == [0, 1, 0, 0]
    assert f["holi"].tolist() == [0, 0, 1, 0]


class Spy:
    """Records the latest training target date for every refit."""

    name = "spy"
    requires = ["y_t"]
    seen = []

    def fit(self, rows):
        Spy.seen.append(rows.index.max())
        return self

    def predict(self, rows):
        Spy.seen.append(("predict", rows.index.min()))
        return rows["y_t"].to_numpy()


@pytest.mark.parametrize("h", [1, 7])
def test_backtest_never_trains_on_targets_after_the_origin(h):
    Spy.seen = []
    df = synthetic()
    backtest.backtest(df, h, [Spy], str(df.index[700].date()), str(df.index[-1].date()), refit=30)
    fits = [x for x in Spy.seen if not isinstance(x, tuple)]
    preds = [x[1] for x in Spy.seen if isinstance(x, tuple)]
    for fit_max, first_target in zip(fits, preds):
        # trained on targets up to the origin; the first forecast is h days after it
        assert fit_max + pd.Timedelta(days=h) <= first_target


def test_models_fit_and_beat_naive_on_a_clean_series():
    df = synthetic(days=1200)
    r = backtest.backtest(df, 1, [models.Persistence, models.LevelRegression, models.Boosting],
                          str(df.index[900].date()), str(df.index[-1].date()), refit=90)
    s = backtest.scores(r, models.Persistence.name)
    assert s.loc[models.LevelRegression.name, "MAE / reference"] < 0.9
    assert s.loc[models.Boosting.name, "MAE / reference"] < 1.0


def test_diebold_mariano_at_horizon_one_is_the_paired_t_test():
    rng = np.random.default_rng(1)
    e1, e2 = rng.normal(0, 1, 300), rng.normal(0, 1.2, 300)
    dm, p = backtest.diebold_mariano(e1, e2, 1)
    ref = stats.ttest_rel(np.abs(e1), np.abs(e2))
    assert dm == pytest.approx(ref.statistic)
    assert p == pytest.approx(ref.pvalue)
    assert backtest.diebold_mariano(e2, e1, 1)[0] == pytest.approx(-dm)


def test_interval_coverage():
    rng = np.random.default_rng(2)
    past = rng.normal(0, 0.02, 5000)
    pred = np.full(5000, 100.0)
    actual = pred * (1 + rng.normal(0, 0.02, 5000))
    assert backtest.interval_coverage(past, actual, pred) == pytest.approx(0.9, abs=0.02)
