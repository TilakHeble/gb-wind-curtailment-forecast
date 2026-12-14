# How much wind will Britain pay to switch off tomorrow?

*Executive summary. [Live dashboard](https://gb-wind-curtailment-forecast.streamlit.app/). Details in the
[data card](data_card.md), [model card](model_card.md) and the two notebooks.*

## The question

Most of Britain's wind farms are in Scotland; most electricity demand is in England. When the wind is strong, the
transmission network between them fills up, and the system operator pays Scottish wind farms to turn down and other
generators nearer demand to turn up. This **curtailment** has become one of the largest costs in running the grid.
Wind farm owners and traders, battery and flexibility providers (who earn money absorbing wind that would otherwise
be wasted), suppliers and network planners all want to know, **a day ahead, how much wind will be curtailed in each
half hour**. Can it be forecast from public data?

## How it was tested

* **Data:** every bid accepted from a wind farm in the balancing mechanism, January 2022 to November 2026 (Elexon),
  the system operator's own wind forecast published about 54 hours ahead, day-ahead demand forecasts, and wind
  forecasts at 12 Scottish and English wind areas (Open-Meteo). 86,000 half hours.
* **The target is right:** the totals reproduce published analyses: about 10 TWh curtailed in 2025, with Seagreen
  (2.9 TWh), Moray East (1.8) and Moray West (1.4) the most curtailed farms.
* **Validation through time:** train on 2022-2024, tune on January-June 2025, score once on July 2025 to November 2026.
* **Two input sets:** *strict day-ahead* (only what is genuinely known the day before) and *with area weather*
  (adds regional wind forecasts; the archived forecasts are short-range, so this is an upper bound).
* **Models:** persistence, a wind-forecast curve (a desk analyst's spreadsheet), LightGBM, and three deep learning
  models: an MLP, and an LSTM and a Transformer that forecast all 48 half hours of the day together.

## The answer

| Model (scored on Jul 2025 - Nov 2026) | Inputs | Error (MWh per half hour) | R² |
|---|---|---|---|
| Persistence (two days earlier) | | 774 | -0.63 |
| Wind-forecast curve | GB wind forecast | 456 | 0.37 |
| LightGBM | strict day-ahead | 421 | 0.49 |
| **Transformer** | **strict day-ahead** | **389** | **0.54** |
| LightGBM | + area weather | 249 | 0.79 |
| **Transformer** | **+ area weather** | **212** | **0.84** |

Mean curtailment in the test period was 700 MWh per half hour.

**Six findings:**

1. **Curtailment has nearly tripled**, from 3.9 TWh in 2022 to 10.2 TWh in 2025 and 11.8 TWh in the first 11 months of
   2026, as new Scottish wind connected faster than the network south. Two-thirds of half hours in 2026 had some.
2. **It is a Scottish problem.** All of the most curtailed farms are in Scotland, and curtailment rises steeply with
   Scottish wind at almost any level of English wind.
3. **Deep sequence models forecast it best.** The Transformer beats gradient-boosted trees by 8% with strict inputs and
   15% with area weather, and leads in every quarter of the test period, because it shapes the whole day's profile at
   once.
4. **Regional wind information is worth more than any model choice.** Knowing where the wind will blow roughly halves
   the error. The GB wind total, which the industry's day-ahead forecast gives, cannot show it.
5. **Heavy curtailment is easy to flag:** half hours over 1,000 MWh are ranked with AUC 0.90 (strict) and 0.98
   (with weather).
6. **Uncertainty must be calibrated.** Raw 80% prediction ranges covered only about half of outcomes as the system grew;
   conformal calibration raises this to 73-75%.

## How much to trust it

* **The system keeps changing.** Curtailment grew throughout the test period; errors rise with the level, and models
  should be retrained as new capacity and network upgrades arrive.
* **Forecasts aim for the median.** They run below the average on this skewed quantity (by 70-150 MWh per half hour).
  For monthly volumes, use a mean-targeted model; a rolling rescaling removes the bias but increases half-hourly error.
* **Volumes, not money:** bid prices were not used.
* **The weather result is an upper bound:** archived area forecasts are more accurate than a real day-ahead forecast.

## Recommendations

1. **Battery and flexibility operators:** use the day-ahead profile to plan charging in Scotland for the half hours
   flagged for heavy curtailment; the flag is reliable even with strict inputs.
2. **Wind farm owners and traders:** use the calibrated range, not the point forecast, when bidding; the point forecast
   is deliberately conservative.
3. **Forecast providers:** invest in **regional** day-ahead wind forecasts for Scotland; they are the single biggest
   improvement available.
4. **Operating the model:** retrain quarterly and re-check interval coverage monthly; recalibrate the ranges when
   coverage drifts below 70%.

*Data: Elexon Insights API (BSC Open Data Licence); Open-Meteo (CC BY 4.0).*
