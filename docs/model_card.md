# Model card: day-ahead wind curtailment forecast

| | |
|---|---|
| **Purpose** | Forecast, on day D-1, GB wind curtailment (MWh accepted as bids on wind units) in each half hour of day D |
| **Champion** | Transformer encoder over the 48 half hours of the day (2 layers, 4 heads, width 64, learned position embeddings, softplus output), trained with mean absolute error, average of 3 seeds |
| **Operational alternative** | LightGBM (strict inputs, L1 loss, early stopping on H1 2025); used live in the dashboard and for 10th/90th percentile ranges |
| **Inputs (strict)** | GB wind forecast (earliest, ~54 h ahead), wind share of demand, national and transmission demand forecasts, calendar, curtailment two days earlier, 28-day recent level |
| **Inputs (weather)** | strict + Open-Meteo 100 m wind at 12 areas, Scottish and English power-curve output, gusts, direction, temperature |
| **Training data** | January 2022 to December 2024 (about 1,090 days); validation January to June 2025 |
| **Not for** | Settlement, billing or any decision that needs actual bid volumes; forecasting curtailment of a single wind farm |

## Performance (test: July 2025 to November 2026, 24,864 half hours, mean 700 MWh)

| Metric | Transformer, strict | Transformer, weather | LightGBM, strict |
|---|---|---|---|
| MAE (MWh per half hour) | 389 | 212 | 421 |
| RMSE | 585 | 346 | 614 |
| R² | 0.54 | 0.84 | 0.49 |
| Daily volume error (WAPE) | 46% | 23% | 51% |
| AUC for half hours over 1,000 MWh | 0.90 | 0.98 | 0.88 |
| Mean bias (MWh) | -74 | -71 | -125 |
| Skill against persistence | 50% | 73% | 46% |

Quarterly MAE (strict) ranged from 288 to 506 MWh, growing with the level of curtailment. The Transformer led LightGBM
in every quarter in both settings.

**Prediction ranges** (LightGBM quantile models, 10th and 90th percentiles, widened by conformal calibration on H1
2025): 75% coverage on test (strict), 73% (weather), against an 80% target. Mean width 960 MWh (strict), 520 MWh
(weather).

## Risks and limitations

* **Growth and network change.** Curtailment nearly tripled in four years. New wind farms, batteries and transmission
  upgrades (for example new subsea links from Scotland) change the relationship; retrain quarterly.
* **Median forecasts.** Trained with absolute error, the models forecast the median and run below the mean. Totals over
  weeks or months are underestimated.
* **Weather inputs are an upper bound.** The archive's area forecasts are short-range; a production system should use
  true day-ahead regional forecasts.
* **GB total only.** The target sums all wind units; it is not a per-farm forecast.
* **Volumes, not costs.** Bid prices are not modelled.
