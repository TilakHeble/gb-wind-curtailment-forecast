"""Collect the data: wind curtailment, the system operator's forecasts, and weather.

All sources are free and need no API key:

* **Elexon Insights API** (https://data.elexon.co.uk), the GB electricity market data service:
  - BM unit reference data: which balancing mechanism units are wind farms.
  - Bid acceptance volumes per unit and settlement period: when a wind farm is paid to *reduce* output (a bid
    accepted by the system operator), that is curtailment.
  - Wind generation forecast, earliest version (published about two days ahead), hourly.
  - Day-ahead demand forecast, earliest version, half-hourly.
  - Actual wind and solar generation by type.
* **Open-Meteo**: weather at 12 wind areas (Scottish and English onshore and offshore), both as forecast
  (historical forecast API) and as later observed (ERA5 reanalysis archive).

    python scripts/collect.py              # everything, resumable (about 30-45 minutes)
    python scripts/collect.py --only acceptances

Data from Elexon is provided under the BSC Open Data Licence; Open-Meteo data under CC BY 4.0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
START, END = date(2022, 1, 1), date(2026, 11, 30)
HEADERS = {"User-Agent": "gb-wind-curtailment-forecast research project (github.com/TilakHeble)"}

# wind areas: (name, latitude, longitude)
POINTS = [
    ("Caithness & Sutherland", 58.40, -3.60), ("Orkney", 59.00, -3.10), ("Moray Firth offshore", 58.20, -3.00),
    ("Highlands (Great Glen)", 57.30, -4.60), ("Aberdeenshire", 57.20, -2.70), ("Forth & Tay offshore", 56.40, -2.20),
    ("Central Scotland", 55.90, -3.90), ("Southern Uplands", 55.35, -3.40), ("Ayrshire & Galloway", 55.20, -4.50),
    ("Irish Sea offshore", 53.80, -3.60), ("Dogger Bank & Hornsea", 54.30, 1.80), ("East Anglia offshore", 52.60, 2.20),
]
WEATHER_VARS = "wind_speed_100m,wind_direction_100m,wind_gusts_10m,temperature_2m"


def session():
    import requests
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def get_json(s, url, params=None, retries=6):
    for k in range(retries):
        try:
            r = s.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):
                return None
        except Exception:
            pass
        time.sleep(2 ** k)
    raise RuntimeError(f"failed: {url} {params}")


def days(a=START, b=END):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def weeks(a=START, b=END):
    d = a
    while d <= b:
        e = min(d + timedelta(days=7), b + timedelta(days=1))
        yield d, e
        d = e


# ----------------------------------------------------------------------------- Elexon
def bm_units():
    s = session()
    data = get_json(s, f"{ELEXON}/reference/bmunits/all")
    (RAW / "bmunits.json").write_text(json.dumps(data))
    wind = [u for u in data if (u.get("fuelType") or "").upper() == "WIND"]
    print(f"  {len(data):,} BM units, {len(wind)} wind")
    return {u["elexonBmUnit"] for u in wind}


def acceptances(wind: set[str], workers: int = 4):
    """Bid acceptance volumes for wind units, one file per month (jsonl rows: unit, date, period, MWh)."""
    out = RAW / "acceptances"
    out.mkdir(parents=True, exist_ok=True)
    s = session()

    def one(d: date):
        js = get_json(s, f"{ELEXON}/balancing/settlement/acceptance/volumes/all/bid/{d.isoformat()}",
                      {"format": "json"})
        rows = []
        for r in (js or {}).get("data", []):
            if r.get("bmUnit") in wind:
                rows.append({"bmUnit": r["bmUnit"], "settlementDate": r["settlementDate"],
                             "settlementPeriod": r["settlementPeriod"], "acceptanceId": r.get("acceptanceId"),
                             "volume": r.get("totalVolumeAccepted")})
        return d, rows, js is not None

    months = {}
    for d in days():
        months.setdefault(d.strftime("%Y-%m"), []).append(d)
    for m, ds in months.items():
        f = out / f"{m}.jsonl"
        if f.exists():
            continue
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, ds))
        missing = [d.isoformat() for d, _, ok in res if not ok]
        tmp = f.with_suffix(".part")
        with tmp.open("w") as fh:
            for _, rows, _ in res:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        tmp.replace(f)
        n = sum(len(r) for _, r, _ in res)
        print(f"  acceptances {m}: {n:,} wind rows, {time.time() - t0:.0f}s"
              + (f", missing days {missing}" if missing else ""), flush=True)


def ranged(name: str, path: str, chunk=weeks):
    """Endpoints that take from/to: fetch in 7-day chunks into one jsonl."""
    f = RAW / f"{name}.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(line)["_chunk"] for line in f.open() if line.strip()}
    s = session()
    n = 0
    with f.open("a") as fh:
        for a, b in chunk():
            key = a.isoformat()
            if key in done:
                continue
            js = get_json(s, f"{ELEXON}{path}", {"from": a.isoformat(), "to": b.isoformat(), "format": "json"})
            for r in (js or {}).get("data", []):
                r["_chunk"] = key
                fh.write(json.dumps(r) + "\n")
            fh.write(json.dumps({"_chunk": key, "_marker": True}) + "\n")
            n += 1
            if n % 26 == 0:
                print(f"  {name}: up to {a}", flush=True)
    print(f"  {name}: done")


# ----------------------------------------------------------------------------- weather
def weather():
    s = session()
    out = RAW / "weather"
    out.mkdir(parents=True, exist_ok=True)
    for kind, url in (("forecast", "https://historical-forecast-api.open-meteo.com/v1/forecast"),
                      ("observed", "https://archive-api.open-meteo.com/v1/archive")):
        for name, lat, lon in POINTS:
            for y in range(START.year, END.year + 1):
                f = out / f"{kind}_{name.split(' ')[0].lower()}_{lat}_{lon}_{y}.json"
                if f.exists():
                    continue
                a = max(date(y, 1, 1), START)
                b = min(date(y, 12, 31), END)
                js = get_json(s, url, {"latitude": lat, "longitude": lon, "start_date": a.isoformat(),
                                       "end_date": b.isoformat(), "hourly": WEATHER_VARS, "timezone": "UTC",
                                       "wind_speed_unit": "ms"})
                if js is None:
                    print(f"  no {kind} weather for {name} {y}")
                    continue
                js["_point"] = name
                f.write_text(json.dumps(js))
                time.sleep(0.5)          # Open-Meteo free tier: be gentle
            print(f"  weather {kind}: {name}", flush=True)


STEPS = ["acceptances", "windfor", "demand", "generation", "weather"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=STEPS)
    a = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    steps = [a.only] if a.only else STEPS
    t0 = time.time()
    if "acceptances" in steps:
        acceptances(bm_units())
    if "windfor" in steps:
        ranged("wind_forecast", "/forecast/generation/wind/earliest")
    if "demand" in steps:
        ranged("demand_forecast", "/forecast/demand/day-ahead/earliest")
    if "generation" in steps:
        ranged("wind_solar_actual", "/generation/actual/per-type/wind-and-solar")
    if "weather" in steps:
        weather()
    print(f"all done in {(time.time() - t0) / 60:.0f} minutes. Tell Claude the data is ready.")


if __name__ == "__main__":
    sys.exit(main())
