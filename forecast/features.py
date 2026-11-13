"""Features for forecasting demand on day d from the end of day t = d - h.

Everything here is a function of the target day d and the horizon h, and only uses demand
up to day t, so a forecast never sees the value it is predicting. Weather comes in two kinds:
`oracle` uses day d's observed weather as a stand-in for a weather forecast (an upper bound
on what weather can add), and `known` uses only weather up to day t.
"""

import holidays
import numpy as np
import pandas as pd

LOCKDOWN = ("2020-03-25", "2020-06-30")  # the national lockdown and its first unlock phase


def holiday_flags(index: pd.DatetimeIndex) -> pd.DataFrame:
    years = range(index.year.min(), index.year.max() + 1)
    cal = holidays.India(years=years)
    names = pd.Series([cal.get(d, "") for d in index.date], index=index)
    diwali = {d for d, n in cal.items() if "Diwali" in n}
    holi = {d for d, n in cal.items() if "Holi" in n}
    days = index.date
    return pd.DataFrame({
        "diwali": [d in diwali for d in days],
        "after_diwali": [(pd.Timestamp(d) - pd.Timedelta(days=1)).date() in diwali for d in days],
        "holi": [d in holi for d in days],
        "holiday": (names != "").to_numpy(),
    }, index=index).astype(float)


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    doy = index.day_of_year.to_numpy() / 365.25
    out = {f"dow_{k}": (index.day_of_week == k).astype(float) for k in range(1, 7)}
    for k in range(1, 5):
        out[f"sin{k}"] = np.sin(2 * np.pi * k * doy)
        out[f"cos{k}"] = np.cos(2 * np.pi * k * doy)
    out["years"] = (index - pd.Timestamp("2013-04-01")).days.to_numpy() / 365.25
    out["lockdown"] = ((index >= LOCKDOWN[0]) & (index <= LOCKDOWN[1])).astype(float)
    return pd.DataFrame(out, index=index).join(holiday_flags(index))


def weather_terms(w: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tmax": w["tmax"], "tmean": w["tmean"], "rain": w["rain"],
        "cooling": (w["tmean"] - 24).clip(lower=0),  # degrees above a comfortable 24 C
    }, index=w.index)


def build(df: pd.DataFrame, h: int, weather: str = "oracle") -> pd.DataFrame:
    """One row per target day d. Columns: y (demand on d), level (mean demand over the 7 days
    ending at t = d - h), and the features."""
    y = df["energy"]
    level = y.rolling(7, min_periods=6).mean().shift(h)  # known at t
    out = pd.DataFrame({"y": y, "level": level}, index=df.index)
    out["y_t"] = y.shift(h)  # last observed day
    out["same_weekday_last_week"] = y.shift(7) if h <= 7 else np.nan
    out["same_day_last_year"] = y.shift(364)  # same weekday, 52 weeks back
    out["level_last_year"] = level.shift(364)
    for k in range(14):  # the last two weeks, relative to the level
        out[f"lag{k}"] = y.shift(h + k) / level
    cal = calendar(df.index)
    out = out.join(cal)
    w = weather_terms(df)
    if weather == "oracle":
        out = out.join(w)
    elif weather == "known":
        out = out.join(w.shift(h))
    else:
        raise ValueError("weather must be 'oracle' or 'known'")
    # weather on d compared with the week the level was measured over: hotter than last week
    # means more cooling demand than the level shows
    wk = w.rolling(7, min_periods=6).mean().shift(h)
    for c in ("tmax", "tmean", "cooling"):
        out[f"{c}_vs_week"] = out[c] - wk[c]
    # holidays inside the level's week pull it down
    out["holidays_in_level_week"] = cal["holiday"].rolling(7, min_periods=1).sum().shift(h)
    out["h"] = float(h)
    return out
