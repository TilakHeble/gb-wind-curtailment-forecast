# Data card: GB wind curtailment, January 2022 to November 2026

## Sources and licences

| Source | Dataset | Licence |
|---|---|---|
| Elexon Insights API | BM unit reference (fuel type); settlement bid acceptance volumes; wind generation forecast (earliest); day-ahead demand forecast (earliest); actual wind and solar generation | BSC Open Data Licence |
| Open-Meteo | historical forecast API and ERA5 archive: wind speed and direction at 100 m, gusts at 10 m, temperature, hourly, at 12 wind areas | CC BY 4.0 |

No API key is needed. `scripts/collect.py` downloads everything (about 380 MB) in 30-45 minutes.

## Target

**curtail_mwh**: for each settlement period (half hour), the sum over all wind BM units of accepted *bid* volumes
(bids reduce output), in MWh. 287 BM units are classed as wind. Settlement periods are converted to UTC start times,
including the 46- and 50-period clock-change days.

**Validation against published figures:** about 10 TWh curtailed in 2025 (Montel's 2025 report also gives 10 TWh for
Great Britain); Seagreen 2.86 TWh, Moray East 1.76 TWh and Moray West 1.38 TWh in 2025 (Modo Energy: 2.7, 1.7 and
1.4 TWh).

| Year | TWh curtailed | Half hours with curtailment |
|---|---|---|
| 2022 | 3.90 | 46% |
| 2023 | 4.36 | 40% |
| 2024 | 8.37 | 60% |
| 2025 | 10.24 | 62% |
| 2026 (to November) | 11.80 | 68% |

## Inputs

* **wind_fc_mw:** NESO's GB wind generation forecast as first published (median 54 hours ahead), hourly,
  interpolated to half hours. Genuinely available a day ahead.
* **demand_fc_mw, tsd_fc_mw:** day-ahead national and transmission system demand forecasts (earliest version).
* **ws_<area>, wd_scot_*, gust_scot, temp_scot:** Open-Meteo historical forecasts. These stitch together the first
  hours of successive forecast runs, so they are short-range forecasts (correlation 0.89-0.98 with ERA5) and more
  accurate than a true day-ahead forecast. Models are reported with and without them.
* **pc_scot, pc_eng:** wind speeds converted to expected share of capacity with a generic turbine power curve
  (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s), averaged over Scottish and English areas.
* **lag2d_*:** curtailment in the same half hour two days earlier, and that day's total.
* Calendar: UK local hour, day of week, month, weekend, day of year.

## Splits

| Split | Dates | Half hours | With curtailment | TWh |
|---|---|---|---|---|
| train | Jan 2022 - Dec 2024 | 52,608 | 48.8% | 16.6 |
| valid | Jan 2025 - Jun 2025 | 8,688 | 60.7% | 4.7 |
| test | Jul 2025 - Nov 2026 | 24,864 | 66.0% | 17.4 |

## Limitations

* **Volumes, not costs.** Bid prices are not collected; the target is energy curtailed, not money paid.
* **GB total, not by region.** Most transmission-connected wind units have no region in the reference data. The most
  curtailed farms are all Scottish, consistent with published analyses that put most curtailment in northern Scotland.
* **Growth.** Curtailment almost tripled between 2022 and 2026 as new Scottish capacity connected; the test period is a
  larger system than the training period.
* **Missing data** is rare: demand forecast 0.2% of half hours, actual wind 4% (analysis only).
