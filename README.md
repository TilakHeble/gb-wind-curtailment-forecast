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

> **Status: in progress.** Part 1 (data collection, the half-hourly dataset and data analysis) is here.
> Part 2 (models) and part 3 (dashboard and write-up) follow.

![Monthly curtailment](outputs/figures/monthly_curtailment.png)

## First findings (part 1)

* **Curtailment has nearly tripled:** 3.9 TWh in 2022, 10.2 TWh in 2025 and 11.8 TWh in the first 11 months of 2026.
  Two-thirds of half hours in 2026 had some wind turned down.
* **It is a Scottish problem.** The most curtailed farms in 2025 were Seagreen (2.9 TWh), Moray East (1.8), Moray
  West (1.4) and Viking (1.1), all in Scotland. The totals match published analyses of the same market data.
* **Wind drives it, and where the wind blows matters.** Above a GB wind forecast of 15 GW almost every half hour is
  curtailed; Scottish wind is more closely related to curtailment than the GB total. Curtailment is highest overnight,
  when demand is low.
* **The target is zero-inflated and heavy-tailed** (45% of half hours have none; the largest exceed 4,000 MWh).

Details: [data notebook](notebooks/01_data.ipynb) and [data card](docs/data_card.md).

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
python scripts/build_notebooks.py
pytest -q
```

## Repository

```
src/curtail/     collect (Elexon, Open-Meteo), dataset (half-hourly table, features, splits)
scripts/         collect.py entry point, notebook builder
notebooks/       01 data
docs/            data card
outputs/         tables and figures
tests/           unit tests
```
