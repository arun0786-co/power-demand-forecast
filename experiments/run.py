"""Backtest every model on the last two years and write results/backtest.md and figures.

    python -m experiments.run
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast import backtest, data, features, models

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEST_START, TEST_END = "2024-11-12", "2026-11-11"
REFERENCE = models.WeeklyNaive.name
# the model with the lowest day-ahead error in every setting below; the error analysis and the
# interval use it
BEST = models.LevelRegression.name
ACCENT, DARK, GREY, LIGHT = "#b3261e", "#222222", "#8a8a8a", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def table(df: pd.DataFrame, fmt="{:.2f}") -> list[str]:
    cols = list(df.columns)
    out = ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in df.iterrows():
        out.append(f"| {name} | " + " | ".join(fmt.format(v) for v in r) + " |")
    return out


def main():
    hashes = data.fetch()
    df = data.load()
    RESULTS.mkdir(exist_ok=True)
    lines = ["# Forecasting India's daily electricity demand", "",
             f"Target: all-India energy met (MU per day). Test: forecasts for {TEST_START} to {TEST_END}, "
             "models refit every 30 days on everything before the forecast origin. "
             f"Demand file SHA-256 {hashes['POSOCO_data.csv'][:12]}... (rows up to {TEST_END}).", ""]
    summary = {}
    results = {}
    for weather in ("oracle", "known"):
        for h in (1, 7):
            classes = models.ALL if weather == "oracle" else [models.WeeklyNaive, models.LevelRegression,
                                                              models.Boosting]
            r = backtest.backtest(df, h, classes, TEST_START, TEST_END, weather=weather)
            results[(weather, h)] = r
            s = backtest.scores(r, REFERENCE)
            title = ("observed weather on the target day (a perfect weather forecast)" if weather == "oracle"
                     else "only weather known at the forecast origin")
            lines += [f"## {h} day{'s' if h > 1 else ''} ahead, {title}", "",
                      f"{len(r)} test days. MAE / reference compares with '{REFERENCE}'.", ""]
            lines += table(s) + [""]
            # is the best model better than the reference, and than boosting?
            for other in (REFERENCE, models.Boosting.name):
                if other in r and BEST in r:
                    dm, p = backtest.diebold_mariano((r[BEST] - r["actual"]).to_numpy(),
                                                     (r[other] - r["actual"]).to_numpy(), h)
                    lines.append(f"- Diebold-Mariano, {BEST} vs {other}: statistic {dm:.2f} "
                                 f"(negative: {BEST} is better), p = {p:.2g}")
            lines.append("")
            summary[f"{weather}_h{h}"] = s.round(4).to_dict(orient="index")

    # intervals, errors by month, worst days: day-ahead boosting with observed weather
    r = results[("oracle", 1)]
    rows = features.build(df, 1, "oracle")
    rel_test = (r["actual"] / r[BEST] - 1)
    cal = rows.loc[r.index, ["diwali", "after_diwali", "holi", "holiday"]]
    worst = rel_test.abs().sort_values(ascending=False).head(12)
    import holidays
    names = holidays.India(years=range(2024, 2027))
    lines += ["## Where the day-ahead model misses most", "",
              "| date | weekday | actual (MU) | forecast (MU) | error | holiday |", "|---|---|---|---|---|---|"]
    for d in worst.index:
        lines.append(f"| {d.date()} | {d.day_name()} | {r.loc[d, 'actual']:,.0f} | {r.loc[d, BEST]:,.0f} | "
                     f"{rel_test[d]:+.1%} | {names.get(d.date(), '')} |")
    hol = cal.any(axis=1)
    lines += ["", f"Mean absolute error on holidays: {rel_test[hol].abs().mean():.1%} ({int(hol.sum())} days); "
              f"on other days: {rel_test[~hol].abs().mean():.1%}.", ""]
    by_month = rel_test.abs().groupby(rel_test.index.month).mean()
    lines += ["Mean absolute percentage error by month: " +
              ", ".join(f"{pd.Timestamp(2000, m, 1).strftime('%b')} {v:.1%}" for m, v in by_month.items()), ""]

    # 90% interval from the model's own errors in the year before the test
    hist = backtest.backtest(df, 1, [models.LevelRegression], "2023-11-12", "2024-11-11")
    past_rel = (hist["actual"] / hist[BEST] - 1).to_numpy()
    cov = backtest.interval_coverage(past_rel, r["actual"].to_numpy(), r[BEST].to_numpy())
    lo, hi = np.quantile(past_rel, [0.05, 0.95])
    lines += [f"A 90% interval from the model's own errors in the year before the test "
              f"(forecast {lo:+.1%} to {hi:+.1%}) covered {cov:.1%} of test days.", ""]
    summary["interval"] = {"low": lo, "high": hi, "coverage": cov}
    (RESULTS / "backtest.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "backtest.json").write_text(json.dumps(summary, indent=1, default=float))
    figures(df, r)
    print("\n".join(lines))


def figures(df: pd.DataFrame, r: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    e = df["energy"]
    ax.plot(e.index, e.to_numpy(), color=GREY, lw=0.5)
    ax.plot(e.rolling(365, min_periods=300).mean().index, e.rolling(365, min_periods=300).mean().to_numpy(),
            color=DARK, lw=1.2, label="365-day mean")
    ax.axvspan(pd.Timestamp(TEST_START), pd.Timestamp(TEST_END), color=LIGHT, alpha=0.6, lw=0, label="test period")
    ax.set_ylabel("energy met (MU per day)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("All-India daily electricity demand, 2013 to 2026", loc="left", fontsize=10)
    fig.savefig(RESULTS / "demand.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.8))
    span = r.loc["2026-04-01":"2026-07-31"]
    ax.plot(span.index, span["actual"], color=DARK, lw=1.2, label="actual")
    ax.plot(span.index, span[BEST], color=ACCENT, lw=1.0, label="day-ahead forecast")
    ax.plot(span.index, span[REFERENCE], color=GREY, lw=0.8, ls="--", label=REFERENCE)
    ax.set_ylabel("MU per day")
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("April to July 2026, day-ahead forecasts", loc="left", fontsize=10, pad=22)
    fig.savefig(RESULTS / "summer_2026.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
