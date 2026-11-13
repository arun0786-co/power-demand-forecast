# Forecasting India's daily electricity demand

Target: all-India energy met (MU per day). Test: forecasts for 2024-11-12 to 2026-11-11, models refit every 30 days on everything before the forecast origin. Demand file SHA-256 20dd68ae1735... (rows up to 2026-11-11).

## 1 day ahead, observed weather on the target day (a perfect weather forecast)

730 test days. MAE / reference compares with 'same weekday last week'.

| model | MAPE % | MAE (MU) | RMSE (MU) | MAE / reference | bias (MU) |
|---|---|---|---|---|---|
| persistence (last observed day) | 2.07 | 99.19 | 131.08 | 0.53 | 0.03 |
| same weekday last week | 3.84 | 187.18 | 256.42 | 1.00 | -0.98 |
| same day last year, scaled by growth | 3.47 | 168.30 | 224.34 | 0.90 | 2.43 |
| regression: trend, calendar, weather | 2.96 | 144.31 | 188.81 | 0.77 | -42.11 |
| regression on the recent level | 1.03 | 49.68 | 68.67 | 0.27 | -0.06 |
| gradient boosting on the recent level | 1.11 | 53.86 | 74.43 | 0.29 | 2.13 |
| gradient boosting on raw demand (ablation) | 1.54 | 76.68 | 113.47 | 0.41 | -23.44 |

- Diebold-Mariano, regression on the recent level vs same weekday last week: statistic -22.18 (negative: regression on the recent level is better), p = 1e-83
- Diebold-Mariano, regression on the recent level vs gradient boosting on the recent level: statistic -2.78 (negative: regression on the recent level is better), p = 0.0056

## 7 days ahead, observed weather on the target day (a perfect weather forecast)

730 test days. MAE / reference compares with 'same weekday last week'.

| model | MAPE % | MAE (MU) | RMSE (MU) | MAE / reference | bias (MU) |
|---|---|---|---|---|---|
| persistence (last observed day) | 3.84 | 187.18 | 256.42 | 1.00 | -0.98 |
| same weekday last week | 3.84 | 187.18 | 256.42 | 1.00 | -0.98 |
| same day last year, scaled by growth | 5.21 | 253.92 | 329.50 | 1.36 | -1.62 |
| regression: trend, calendar, weather | 2.99 | 145.66 | 190.29 | 0.78 | -42.55 |
| regression on the recent level | 2.25 | 108.45 | 144.44 | 0.58 | 9.06 |
| gradient boosting on the recent level | 2.52 | 119.98 | 158.88 | 0.64 | -2.28 |
| gradient boosting on raw demand (ablation) | 3.10 | 149.49 | 200.25 | 0.80 | -58.19 |

- Diebold-Mariano, regression on the recent level vs same weekday last week: statistic -7.32 (negative: regression on the recent level is better), p = 6.4e-13
- Diebold-Mariano, regression on the recent level vs gradient boosting on the recent level: statistic -1.93 (negative: regression on the recent level is better), p = 0.054

## 1 day ahead, only weather known at the forecast origin

730 test days. MAE / reference compares with 'same weekday last week'.

| model | MAPE % | MAE (MU) | RMSE (MU) | MAE / reference | bias (MU) |
|---|---|---|---|---|---|
| same weekday last week | 3.84 | 187.18 | 256.42 | 1.00 | -0.98 |
| regression on the recent level | 1.16 | 56.43 | 77.87 | 0.30 | -2.98 |
| gradient boosting on the recent level | 1.30 | 62.86 | 87.57 | 0.34 | 1.37 |

- Diebold-Mariano, regression on the recent level vs same weekday last week: statistic -21.31 (negative: regression on the recent level is better), p = 1e-78
- Diebold-Mariano, regression on the recent level vs gradient boosting on the recent level: statistic -4.17 (negative: regression on the recent level is better), p = 3.4e-05

## 7 days ahead, only weather known at the forecast origin

730 test days. MAE / reference compares with 'same weekday last week'.

| model | MAPE % | MAE (MU) | RMSE (MU) | MAE / reference | bias (MU) |
|---|---|---|---|---|---|
| same weekday last week | 3.84 | 187.18 | 256.42 | 1.00 | -0.98 |
| regression on the recent level | 3.14 | 154.58 | 204.12 | 0.83 | -17.71 |
| gradient boosting on the recent level | 3.77 | 182.78 | 235.76 | 0.98 | -9.48 |

- Diebold-Mariano, regression on the recent level vs same weekday last week: statistic -4.65 (negative: regression on the recent level is better), p = 4e-06
- Diebold-Mariano, regression on the recent level vs gradient boosting on the recent level: statistic -4.03 (negative: regression on the recent level is better), p = 6e-05

## Where the day-ahead model misses most

| date | weekday | actual (MU) | forecast (MU) | error | holiday |
|---|---|---|---|---|---|
| 2026-05-29 | Friday | 5,246 | 5,572 | -5.9% |  |
| 2025-05-23 | Friday | 4,857 | 4,595 | +5.7% |  |
| 2025-05-26 | Monday | 4,631 | 4,383 | +5.7% |  |
| 2025-01-14 | Tuesday | 4,179 | 4,417 | -5.4% |  |
| 2025-08-09 | Saturday | 4,836 | 5,102 | -5.2% |  |
| 2025-10-02 | Thursday | 4,271 | 4,505 | -5.2% | Dussehra; Mahatma Gandhi's Jayanti |
| 2025-05-25 | Sunday | 4,289 | 4,515 | -5.0% |  |
| 2026-08-15 | Saturday | 5,186 | 5,450 | -4.8% | Independence Day |
| 2026-03-03 | Tuesday | 4,735 | 4,971 | -4.8% |  |
| 2025-08-16 | Saturday | 4,728 | 4,518 | +4.7% | Janmashtami (Vaishnava) |
| 2025-10-01 | Wednesday | 4,593 | 4,812 | -4.6% |  |
| 2026-10-20 | Tuesday | 4,759 | 4,985 | -4.5% | Dussehra |

Mean absolute error on holidays: 1.9% (37 days); on other days: 1.0%.

Mean absolute percentage error by month: Jan 1.1%, Feb 0.5%, Mar 1.1%, Apr 1.0%, May 1.6%, Jun 1.0%, Jul 0.9%, Aug 1.2%, Sep 1.1%, Oct 1.3%, Nov 0.8%, Dec 0.6%

A 90% interval from the model's own errors in the year before the test (forecast -2.6% to +2.0%) covered 89.9% of test days.

