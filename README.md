# GB wind curtailment forecast

[![tests](https://github.com/TilakHeble/gb-wind-curtailment-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/TilakHeble/gb-wind-curtailment-forecast/actions/workflows/tests.yml)

On windy days the grid cannot carry all of Scotland's wind power south to where it is used, so the system operator
pays wind farms to turn down, and pays other generators (often gas) nearer demand to turn up. This is **wind
curtailment**, and it costs consumers hundreds of millions of pounds a year.

This project forecasts, a day ahead, **how much wind will be curtailed in each half hour**, from the information
available the day before: the system operator's own wind forecast, the demand forecast and weather forecasts across
Scottish and English wind areas. Deep learning sequence models are compared with gradient-boosted trees.

Who would use it: wind farm operators and traders (curtailment changes their revenue and bidding), energy suppliers
and flexibility providers (battery storage earns money soaking up curtailed wind), and network planners.

**[Live dashboard](https://gb-wind-curtailment-forecast.streamlit.app/)** ·
[executive summary](docs/executive_summary.md) · [data card](docs/data_card.md) · [model card](docs/model_card.md)

![Monthly curtailment](outputs/figures/monthly_curtailment.png)

## Data findings

* **Curtailment has nearly tripled:** 3.9 TWh in 2022, 10.2 TWh in 2025 and 11.8 TWh in the first 11 months of 2026.
  Two-thirds of half hours in 2026 had some wind turned down.
* **It is a Scottish problem.** The most curtailed farms in 2025 were Seagreen (2.9 TWh), Moray East (1.8), Moray
  West (1.4) and Viking (1.1), all in Scotland. The totals match published analyses of the same market data.
* **Wind drives it, and where the wind blows matters.** Above a GB wind forecast of 15 GW almost every half hour is
  curtailed; Scottish wind is more closely related to curtailment than the GB total. Curtailment is highest overnight,
  when demand is low.
* **The target is zero-inflated and heavy-tailed** (45% of half hours have none; the largest exceed 4,000 MWh).

Details: [data notebook](notebooks/01_data.ipynb) and [data card](docs/data_card.md).

## Models

Forecast on day D-1 for all 48 half hours of day D. Trained on 2022-2024, tuned on January-June 2025, scored once on
July 2025 to November 2026 (mean curtailment 700 MWh per half hour).

| Model | Inputs | MAE (MWh per half hour) | R² | Heavy-curtailment AUC |
|---|---|---|---|---|
| Persistence (2 days earlier) | | 774 | -0.63 | 0.60 |
| Wind-forecast curve | GB wind forecast | 456 | 0.37 | 0.89 |
| LightGBM | strict day-ahead | 421 | 0.49 | 0.88 |
| MLP | strict day-ahead | 401 | 0.49 | 0.90 |
| LSTM (48 half hours) | strict day-ahead | 390 | 0.53 | 0.90 |
| **Transformer (48 half hours)** | **strict day-ahead** | **389** | **0.54** | **0.90** |
| LightGBM | + area weather | 249 | 0.79 | 0.98 |
| **Transformer** | **+ area weather** | **212** | **0.84** | **0.98** |

![Benchmark](outputs/figures/benchmark.png)

* **Deep sequence models win.** Forecasting the whole day at once, the Transformer beats gradient-boosted trees by 8%
  with strict day-ahead inputs and by 15% with area weather, and leads in every quarter of the test period.
* **Regional wind matters more than the model.** Adding wind forecasts for Scottish and English areas roughly halves
  the error, because the bottleneck is between Scotland and England. (The archived weather forecasts are short-range,
  so this is an upper bound; see the data card.)
* **Honest uncertainty.** Quantile models' 10-90% bands covered only about half of test outcomes as the system grew;
  conformal calibration on the validation period raises coverage to 73-75%.
* **Forecasts aim for the median,** so they run below the mean on this skewed quantity; a rolling rescaling removes
  the bias but increases absolute error, so it is reported but not used.

Details: [models notebook](notebooks/02_models.ipynb).

## Dashboard

**Live: [gb-wind-curtailment-forecast.streamlit.app](https://gb-wind-curtailment-forecast.streamlit.app/)**
(or locally: `streamlit run app/streamlit_app.py`)

* **Forecast explorer:** any day from January 2025 to November 2026, actual curtailment against the LightGBM, LSTM and
  Transformer forecasts (strict or with weather) and the calibrated 80% range.
* **Trends and wind farms:** monthly curtailment since 2022, the most curtailed farms in 2025, and when in the day and
  year it happens.
* **What drives it:** curtailment against the GB wind forecast, and Scottish against English wind.
* **What if?** a live run of the day-ahead LightGBM model for a hypothetical day (wind, demand, date).
* **Model performance:** the benchmark, calibrated ranges and what the tree model relies on.

The app reads small precomputed tables and runs only the LightGBM model live (no PyTorch), so it runs on a free
server.

## Data

Free, no API key:

* **Elexon Insights API** (BSC Open Data Licence): which balancing mechanism units are wind farms; every bid
  accepted from a wind farm to reduce output (curtailment volume per unit and half hour); the wind generation
  forecast published about two days ahead; the day-ahead demand forecast; actual wind generation.
* **Open-Meteo** (CC BY 4.0): wind speed and direction at 100 m, gusts and temperature at 12 wind areas, both as
  forecast and as later observed (ERA5).

Period: January 2022 to November 2026, half-hourly.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/collect.py                   # about 30-45 minutes, resumable
PYTHONPATH=src python -m curtail.dataset    # half-hourly modelling table
pip install -r requirements-models.txt
PYTHONPATH=src python -m curtail.modeling   # benchmarks and LightGBM (about 1 minute)
PYTHONPATH=src python -m curtail.deep       # MLP, LSTM, Transformer x 2 input sets x 3 seeds (about 10 minutes on CPU)
PYTHONPATH=src python -m curtail.app_data   # dashboard tables
streamlit run app/streamlit_app.py
python scripts/build_notebooks.py
pytest -q
```

## Repository

```
src/curtail/     collect (Elexon, Open-Meteo), dataset (half-hourly table, features, splits),
                 modeling (benchmarks, LightGBM, metrics, intervals), deep (MLP, LSTM, Transformer),
                 app_data (dashboard tables)
app/             Streamlit dashboard and its precomputed data
scripts/         collect.py entry point, notebook builder
notebooks/       01 data, 02 models
docs/            executive summary, data card, model card
outputs/         tables, figures and trained models
tests/           unit tests
```
