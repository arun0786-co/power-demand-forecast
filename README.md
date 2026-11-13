# Forecasting India's daily electricity demand

Day-ahead and week-ahead forecasts of all-India electricity consumption ("energy met",
in million units per day). The data runs from April 2013 to November 2026. The models are
backtested over two full years with no look-ahead, and compared with Diebold-Mariano tests.

![demand](results/demand.png)

## Result

On 730 test days (12 November 2024 to 11 November 2026):

| model | 1 day ahead, MAPE | 7 days ahead, MAPE |
|---|---|---|
| same weekday last week | 3.84% | 3.84% |
| persistence (yesterday's demand) | 2.07% | 3.84% |
| same day last year, scaled by growth | 3.47% | 5.21% |
| regression on trend, calendar and weather | 2.96% | 2.99% |
| **regression on the recent level** | **1.03%** | **2.25%** |
| gradient boosting on the recent level | 1.11% | 2.52% |
| gradient boosting on raw demand | 1.54% | 3.10% |

These use the observed weather of the target day, as a stand-in for a perfect weather
forecast. Using only weather known when the forecast is made:

| model | 1 day ahead | 7 days ahead |
|---|---|---|
| regression on the recent level | 1.16% | 3.14% |
| gradient boosting on the recent level | 1.30% | 3.77% |
| same weekday last week | 3.84% | 3.84% |

- **The best model is a ridge regression,** and it beats gradient boosting in every setting.
  Its error is 1.03% against 1.11% day ahead (Diebold-Mariano p = 0.006). Without the
  target day's weather it is 1.16% against 1.30% (p = 3e-5).
- **The model predicts the ratio of demand to the average of the last 7 days,** from
  calendar terms, weather, the change in weather from that week, and the last two weeks'
  daily ratios. Predicting that ratio rather than demand itself is what matters:
  - the same trees on raw demand reach only 1.54%;
  - they under-forecast by 23 MU a day, because trees cannot predict above anything they
    have seen, and demand grows about 5% a year;
  - the regression on trend, calendar and weather, with no recent demand, is off by
    42 MU a day for a similar reason.
- **A week ahead, weather forecasts are what make a model worth having.** With the actual
  weather, the best model is 42% better than "same weekday last week". With only the
  weather known at the origin it is 17% better, and boosting is no better at all (p = 0.66).
- **Calibration.** A 90% interval built from the model's own errors in the year before the
  test (−2.6% to +2.0% around the forecast) covered 89.9% of test days.

## Where it goes wrong

- **Holidays.** Mean absolute error is 1.9% on the 37 holidays in the test period and 1.0%
  on other days. The larger misses include:
  - Dussehra and Gandhi Jayanti (2 October 2025, −5.2%);
  - Independence Day 2026 (−4.8%);
  - Makar Sankranti (14 January 2025, −5.4%), which the national holiday calendar does not
    list.
- **Heat.** Late May has the largest misses in both directions: +5.7% on 23 and
  26 May 2025, and −5.9% on 29 May 2026. My reading, not something I tested: a dozen city
  temperatures cannot see local heat waves, or the pre-monsoon storms that end them.
- **By month,** error is highest in May (1.6%) and lowest in February (0.5%).

![summer](results/summer_2026.png)

## How it works

- **Data** (`forecast/data.py`):
  - **Demand:** Grid-India's daily power supply position reports, as compiled by Robbie
    Andrew (CICERO). That covers 4,973 days, 24 of them missing.
  - **Weather:** Open-Meteo's historical archive (ERA5) for 12 cities across the five grid
    regions. Each region's temperature is weighted by its share of energy: West 31.5%,
    North 29.9%, South 25.8%, East 11.5%, Northeast 1.3%.
  - **Fixed period.** The demand file grows daily, so the analysis is fixed to end on
    11 November 2026 and the file's hash is printed with the results.
- **Features** (`forecast/features.py`): a forecast for day d at horizon h is made at the
  end of day t = d − h. The features are:
  - weekday, and annual Fourier terms;
  - Diwali, the day after Diwali, Holi and other national holidays, from the `holidays`
    package;
  - a flag for the 2020 lockdown, so it does not distort the fit;
  - weather, plus the change in weather from the week the level was measured over;
  - holidays inside that week;
  - the last 14 days divided by the level.
- **Models** (`forecast/models.py`): three baselines, two ridge regressions, gradient
  boosting, and the raw-demand boosting ablation.
- **Backtest** (`forecast/backtest.py`):
  - each model is refit every 30 days on all targets up to the forecast origin;
  - every model is scored on the same days;
  - Diebold-Mariano tests use Newey-West variance with h − 1 lags and the Harvey,
    Leybourne and Newbold correction.

## Tests

`pytest` runs 13 tests in about 3 seconds:

- **No feature leaks the future.** On synthetic data, changing every demand value on and
  after a date must leave all features of earlier forecasts unchanged. The same check covers
  "known" weather, at both horizons.
- **No model trains on the future.** A spy model checks that no refit ever trains on a
  target after the forecast origin.
- **Baselines and holidays** are checked by hand.
- **Diebold-Mariano at h = 1** equals scipy's paired t-test exactly.
- **The interval coverage** is right on simulated errors.

## Run it

```
uv venv && uv pip install -e ".[dev]"
pytest
python -m experiments.run          # downloads about 5 MB, then a few minutes
```

One practical note: the trees run on one thread. On a few thousand rows, OpenMP threads cost
more than they save. With another job busy on the machine, one fit took 10 seconds on all
cores and 0.8 seconds on one.

## Limits

- **"Oracle" weather is an upper bound.** A real day-ahead forecast would land between the
  oracle and known-weather rows.
- **Regional festivals are missing.** Makar Sankranti, Pongal, Chhath and Onam are not in
  the national calendar the features use, and the misses show it.
- **National totals only.** State-level demand is in the data but not modelled.
- **No intraday or peak (MW) forecasts.**

## Sources

- Andrew, R. Indian Energy and Emissions Data, <https://robbieandrew.github.io/india/>,
  compiled from Grid-India daily reports. See also Andrew, R. (2020), Timely estimates of
  India's annual and monthly fossil CO2 emissions, Earth System Science Data 12,
  2411-2421.
- Open-Meteo historical weather API (ERA5 reanalysis), <https://open-meteo.com/>.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. Journal of
  Business and Economic Statistics 13(3).
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean
  squared errors. International Journal of Forecasting 13(2).
