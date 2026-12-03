"""Post-cutoff datasets: tasks the LLM cannot have memorised.

Opus 5.5's training cutoff is June 2026. These tables are built from Open-Meteo weather (ERA5 reanalysis) and
air-quality (CAMS) data for 1 July - 30 November 2026, so no row existed when the model was trained, and the tasks
were assembled here for this benchmark (they are not a published ML dataset). Domain knowledge (meteorology,
air pollution) can still help; memorising the dataset cannot.

    python bench/fresh.py          # download (once) into bench/fresh_data/*.csv, then print a summary

Data: Open-Meteo.com, CC BY 4.0 (https://open-meteo.com/en/licence).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "fresh_data"
START, END = "2026-07-01", "2026-11-30"

# A spread of climates (lat, lon). City names are not given to the model, only latitude.
CITIES = {
    "madrid": (40.42, -3.70), "london": (51.51, -0.13), "oslo": (59.91, 10.75), "rome": (41.90, 12.50),
    "cairo": (30.04, 31.24), "lagos": (6.52, 3.38), "nairobi": (-1.29, 36.82), "cape_town": (-33.92, 18.42),
    "mumbai": (19.08, 72.88), "delhi": (28.61, 77.21), "singapore": (1.35, 103.82), "beijing": (39.90, 116.40),
    "tokyo": (35.68, 139.69), "sydney": (-33.87, 151.21), "auckland": (-36.85, 174.76), "jakarta": (-6.21, 106.85),
    "new_york": (40.71, -74.01), "chicago": (41.88, -87.63), "seattle": (47.61, -122.33), "phoenix": (33.45, -112.07),
    "mexico_city": (19.43, -99.13), "bogota": (4.71, -74.07), "lima": (-12.05, -77.04), "buenos_aires": (-34.60, -58.38),
    "sao_paulo": (-23.55, -46.63), "reykjavik": (64.15, -21.94), "moscow": (55.76, 37.62), "dhaka": (23.81, 90.41),
}
WEATHER = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "precipitation_hours",
           "relative_humidity_2m_mean", "dew_point_2m_mean", "pressure_msl_mean", "cloud_cover_mean",
           "wind_speed_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum"]
AIR = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone"]


def _get(url: str, params: dict) -> dict:
    q = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "wspml-benchmark"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    OUT.mkdir(exist_ok=True)
    wpath, apath = OUT / "raw_weather.csv", OUT / "raw_air.csv"
    if wpath.exists() and apath.exists():
        return pd.read_csv(wpath), pd.read_csv(apath)
    ws, airs = [], []
    for city, (lat, lon) in CITIES.items():
        d = _get("https://archive-api.open-meteo.com/v1/archive",
                 {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
                  "daily": ",".join(WEATHER), "timezone": "auto"})
        w = pd.DataFrame(d["daily"]).rename(columns={"time": "date"})
        w.insert(0, "city", city)
        w["latitude"], w["elevation_m"] = lat, d.get("elevation")
        ws.append(w)
        a = _get("https://air-quality-api.open-meteo.com/v1/air-quality",
                 {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
                  "hourly": ",".join(AIR), "timezone": "auto"})
        h = pd.DataFrame(a["hourly"])
        h["date"] = h["time"].str[:10]
        g = h.groupby("date")[AIR].mean().reset_index()
        g.insert(0, "city", city)
        airs.append(g)
        print(f"  fetched {city}", flush=True)
        time.sleep(0.5)
    W, A = pd.concat(ws, ignore_index=True), pd.concat(airs, ignore_index=True)
    W.to_csv(wpath, index=False)
    A.to_csv(apath, index=False)
    return W, A


def build() -> dict[str, pd.DataFrame]:
    W, A = _raw()
    W = W.sort_values(["city", "date"]).reset_index(drop=True)
    nxt = W.groupby("city").shift(-1)
    prev = W.groupby("city").shift(1)

    # Task 1: will it rain tomorrow (>= 1 mm), from today's weather.
    rain = pd.DataFrame({
        "abs_latitude": W["latitude"].abs(),
        "month": pd.to_datetime(W["date"]).dt.month,
        "temp_max_c": W["temperature_2m_max"], "temp_min_c": W["temperature_2m_min"],
        "precip_today_mm": W["precipitation_sum"], "precip_hours_today": W["precipitation_hours"],
        "humidity_mean_pct": W["relative_humidity_2m_mean"], "dew_point_c": W["dew_point_2m_mean"],
        "pressure_msl_hpa": W["pressure_msl_mean"],
        "pressure_change_24h_hpa": W["pressure_msl_mean"] - prev["pressure_msl_mean"],
        "cloud_cover_pct": W["cloud_cover_mean"], "wind_max_kmh": W["wind_speed_10m_max"],
        "solar_radiation_mj_m2": W["shortwave_radiation_sum"],
        "rain_tomorrow": np.where(nxt["precipitation_sum"] >= 1.0, "rain", "dry"),
    })
    rain = rain[nxt["precipitation_sum"].notna() & prev["pressure_msl_mean"].notna()].dropna().reset_index(drop=True)

    # Task 2: will tomorrow's mean PM2.5 exceed 15 ug/m3 (WHO 2021 24-hour guideline), from today's pollution and
    # tomorrow's weather (as a forecast would provide).
    M = W.merge(A, on=["city", "date"], how="inner").sort_values(["city", "date"]).reset_index(drop=True)
    n2 = M.groupby("city").shift(-1)
    air = pd.DataFrame({
        "abs_latitude": M["latitude"].abs(), "month": pd.to_datetime(M["date"]).dt.month,
        "pm25_today": M["pm2_5"], "pm10_today": M["pm10"], "no2_today": M["nitrogen_dioxide"], "ozone_today": M["ozone"],
        "wind_max_today_kmh": M["wind_speed_10m_max"], "precip_today_mm": M["precipitation_sum"],
        "wind_max_tomorrow_kmh": n2["wind_speed_10m_max"], "precip_tomorrow_mm": n2["precipitation_sum"],
        "temp_max_tomorrow_c": n2["temperature_2m_max"], "humidity_tomorrow_pct": n2["relative_humidity_2m_mean"],
        "pm25_high_tomorrow": np.where(n2["pm2_5"] > 15, "high", "ok"),
    })
    air = air[n2["pm2_5"].notna()].dropna().reset_index(drop=True)
    return {"rain_tomorrow": rain, "pm25_tomorrow": air}


DESCRIPTIONS = {
    "rain_tomorrow": "Daily weather observations (reanalysis) for 28 cities around the world, July-November 2026. Predict "
                     "whether it will rain tomorrow (at least 1 mm of precipitation) at the same place, from today's "
                     "weather: absolute latitude, month, max/min temperature, today's precipitation and hours of rain, mean "
                     "relative humidity, dew point, mean sea-level pressure and its change over the last 24 h, mean cloud "
                     "cover, max wind speed and solar radiation.",
    "pm25_tomorrow": "Daily air quality (CAMS model) and weather for 28 cities around the world, July-November 2026. Predict "
                     "whether tomorrow's mean PM2.5 will exceed 15 ug/m3 (the WHO 24-hour guideline), from today's mean "
                     "PM2.5, PM10, NO2 and ozone (ug/m3), today's max wind and precipitation, and tomorrow's forecast max "
                     "wind, precipitation, max temperature and humidity. Absolute latitude and month are also given.",
}
TARGETS = {"rain_tomorrow": "rain_tomorrow", "pm25_tomorrow": "pm25_high_tomorrow"}


def load_fresh(name: str):
    path = OUT / f"{name}.csv"
    if not path.exists():
        for k, df in build().items():
            df.to_csv(OUT / f"{k}.csv", index=False)
    df = pd.read_csv(path)
    t = TARGETS[name]
    return df.drop(columns=[t]), df[t].astype(str), DESCRIPTIONS[name]


if __name__ == "__main__":
    for k, df in build().items():
        df.to_csv(OUT / f"{k}.csv", index=False)
        t = TARGETS[k]
        print(k, df.shape, df[t].value_counts(normalize=True).round(3).to_dict())
