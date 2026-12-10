"""More post-cutoff tasks (1 July - 30 November 2026), from free public APIs, for the extended memorisation study.

    python bench/fresh_more.py      # download raw data once into bench/fresh_data/, build every task, print a summary

Each task is a binary classification with a semantic description. Every row is dated after Opus 5.5's training
cutoff (June 2026), and none of these tables is a published ML dataset. Tasks are capped at 4,500 rows (random sample,
fixed seed) to keep TabPFN affordable on CPU.

Sources: Open-Meteo (weather archive, air quality, marine, flood/GloFAS; CC BY 4.0), USGS earthquake catalogue (public
domain), Hacker News via the Algolia HN Search API, Frankfurter (ECB reference rates).
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from fresh import CITIES, END, START

OUT = Path(__file__).parent / "fresh_data"
CAP = 4500
T0, T1 = 1782864000, 1796083200  # 2026-07-01, 2026-12-01 (UTC)


def _get(url: str, params: dict | None = None):
    q = url + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(5):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "wspml-benchmark"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def _cached(name: str, fetch) -> pd.DataFrame:
    p = OUT / f"raw_{name}.csv"
    if not p.exists():
        OUT.mkdir(exist_ok=True)
        fetch().to_csv(p, index=False)
    return pd.read_csv(p)


def _daily(lat, lon, vars_, extra=None):
    d = _get("https://archive-api.open-meteo.com/v1/archive",
             {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "daily": ",".join(vars_),
              "timezone": "auto", **(extra or {})})
    return pd.DataFrame(d["daily"]).rename(columns={"time": "date"})


# ---------------------------------------------------------------- raw fetchers
WX2 = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "relative_humidity_2m_mean",
       "dew_point_2m_mean", "pressure_msl_mean", "cloud_cover_mean", "wind_speed_10m_max", "wind_gusts_10m_max",
       "wind_direction_10m_dominant", "shortwave_radiation_sum"]


def _weather2():
    out = []
    for city, (lat, lon) in CITIES.items():
        w = _daily(lat, lon, WX2)
        w.insert(0, "city", city)
        w["latitude"] = lat
        out.append(w)
        time.sleep(0.4)
    return pd.concat(out, ignore_index=True)


def _ozone():
    out = []
    for city, (lat, lon) in CITIES.items():
        a = _get("https://air-quality-api.open-meteo.com/v1/air-quality",
                 {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
                  "hourly": "ozone,nitrogen_dioxide", "timezone": "auto"})
        h = pd.DataFrame(a["hourly"])
        h["date"] = h["time"].str[:10]
        g = h.groupby("date").agg(ozone_max=("ozone", "max"), no2_mean=("nitrogen_dioxide", "mean")).reset_index()
        g.insert(0, "city", city)
        out.append(g)
        time.sleep(0.4)
    return pd.concat(out, ignore_index=True)


COASTS = {"galicia": (43.4, -9.3), "biscay": (44.0, -2.0), "portugal": (39.0, -9.6), "ireland_w": (53.3, -10.2),
          "north_sea": (56.0, 3.0), "norway": (62.0, 4.5), "hawaii_n": (21.7, -158.0), "california": (36.5, -122.2),
          "oregon": (45.0, -124.5), "florida_e": (28.0, -80.0), "hatteras": (35.0, -75.0), "chile": (-33.0, -72.0),
          "peru": (-12.0, -77.5), "rio": (-23.2, -43.0), "cape": (-34.5, 18.0), "durban": (-30.0, 31.3),
          "perth": (-32.0, 115.3), "sydney": (-33.9, 151.5), "nz_west": (-37.0, 174.2), "japan": (34.5, 139.5),
          "sri_lanka": (5.8, 80.5), "morocco": (33.7, -7.8), "gulf_of_lion": (43.0, 4.5), "bengal": (20.0, 88.0)}


def _marine():
    out = []
    for name, (lat, lon) in COASTS.items():
        m = _get("https://marine-api.open-meteo.com/v1/marine",
                 {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "timezone": "auto",
                  "daily": "wave_height_max,swell_wave_height_max,wind_wave_height_max,wave_period_max"})
        m = pd.DataFrame(m["daily"]).rename(columns={"time": "date"})
        w = _daily(lat, lon, ["wind_speed_10m_max", "wind_gusts_10m_max", "pressure_msl_mean"])
        m = m.merge(w, on="date")
        m.insert(0, "site", name)
        m["latitude"] = lat
        out.append(m)
        time.sleep(0.4)
    return pd.concat(out, ignore_index=True)


RIVERS = {"danube_vienna": (48.22, 16.38), "rhine_cologne": (50.94, 6.96), "elbe_dresden": (51.05, 13.74),
          "ebro_zaragoza": (41.66, -0.88), "po_piacenza": (45.06, 9.69), "mississippi_stlouis": (38.63, -90.18),
          "ohio_cincinnati": (39.10, -84.51), "columbia_portland": (45.60, -122.70), "amazon_manaus": (-3.14, -60.00),
          "parana_rosario": (-32.95, -60.63), "ganges_patna": (25.60, 85.10), "brahmaputra_guwahati": (26.18, 91.74),
          "yangtze_wuhan": (30.58, 114.30), "mekong_phnompenh": (11.57, 104.93), "niger_niamey": (13.50, 2.10),
          "nile_khartoum": (15.60, 32.50), "congo_kinshasa": (-4.30, 15.30), "murray_mildura": (-34.20, 142.20),
          "volga_volgograd": (48.70, 44.50), "yenisei_krasnoyarsk": (56.00, 92.90), "seine_paris": (48.85, 2.35),
          "loire_tours": (47.40, 0.70), "vistula_warsaw": (52.25, 21.03), "tigris_baghdad": (33.30, 44.40)}


def _rivers():
    out = []
    for name, (lat, lon) in RIVERS.items():
        f = _get("https://flood-api.open-meteo.com/v1/flood",
                 {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "daily": "river_discharge"})
        f = pd.DataFrame(f["daily"]).rename(columns={"time": "date"})
        w = _daily(lat, lon, ["precipitation_sum", "temperature_2m_max"], {"timezone": "GMT"})
        f = f.merge(w, on="date")
        f.insert(0, "river", name)
        f["latitude"] = lat
        out.append(f)
        time.sleep(0.4)
    return pd.concat(out, ignore_index=True)


def _quakes():
    d = _get("https://earthquake.usgs.gov/fdsnws/event/1/query",
             {"starttime": START, "endtime": "2026-12-01", "minmagnitude": 2.5, "format": "geojson", "eventtype": "earthquake"})
    rows = []
    for f in d["features"]:
        p, (lon, lat, depth) = f["properties"], f["geometry"]["coordinates"]
        rows.append({"time_ms": p["time"], "mag": p["mag"], "mag_type": p["magType"], "depth_km": depth,
                     "latitude": lat, "longitude": lon, "nst": p["nst"], "gap": p["gap"], "dmin": p["dmin"],
                     "felt": p["felt"] or 0, "net": p["net"]})
    return pd.DataFrame(rows)


def _hn():
    rng = np.random.default_rng(7)
    rows = []
    for day in sorted(rng.choice(np.arange((T1 - T0) // 86400), 40, replace=False)):
        for q in range(4):  # four 6-hour windows per sampled day, so posting hour is not biased
            a = T0 + int(day) * 86400 + q * 21600
            d = _get("https://hn.algolia.com/api/v1/search_by_date",
                     {"tags": "story", "hitsPerPage": 100,
                      "numericFilters": f"created_at_i>={a},created_at_i<{a + 21600},points>=3"})
            for h in d["hits"]:
                rows.append({"created_at_i": h["created_at_i"], "title": h.get("title") or "", "url": h.get("url") or "",
                             "points": h.get("points") or 0, "tags": ",".join(h.get("_tags", []))})
            time.sleep(0.3)
    return pd.DataFrame(rows).drop_duplicates("created_at_i")


FX = ["USD", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK", "PLN", "CZK", "HUF", "TRY", "ZAR", "MXN", "BRL",
      "INR", "CNY", "KRW", "SGD", "THB", "IDR", "ILS", "DKK"]


def _fx():
    d = _get(f"https://api.frankfurter.dev/v1/2026-05-01..{END}", {"base": "EUR", "symbols": ",".join(FX)})
    return pd.DataFrame([{"date": k, "ccy": c, "rate": v} for k, r in d["rates"].items() for c, v in r.items()])


# ---------------------------------------------------------------- task builders
def _cap(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().reset_index(drop=True)
    return df.sample(n=min(CAP, len(df)), random_state=0).reset_index(drop=True)


def _month(s):
    return pd.to_datetime(s).dt.month


def build() -> dict[str, pd.DataFrame]:
    W = _cached("weather2", _weather2).sort_values(["city", "date"]).reset_index(drop=True)
    nx, pv = W.groupby("city").shift(-1), W.groupby("city").shift(1)
    base = {"abs_latitude": W["latitude"].abs(), "month": _month(W["date"]),
            "temp_max_c": W["temperature_2m_max"], "temp_min_c": W["temperature_2m_min"],
            "precip_today_mm": W["precipitation_sum"], "humidity_mean_pct": W["relative_humidity_2m_mean"],
            "dew_point_c": W["dew_point_2m_mean"], "pressure_msl_hpa": W["pressure_msl_mean"],
            "pressure_change_24h_hpa": W["pressure_msl_mean"] - pv["pressure_msl_mean"],
            "cloud_cover_pct": W["cloud_cover_mean"], "wind_max_kmh": W["wind_speed_10m_max"],
            "wind_dir_deg": W["wind_direction_10m_dominant"], "solar_radiation_mj_m2": W["shortwave_radiation_sum"]}
    tasks = {}
    ok = nx["temperature_2m_max"].notna() & pv["pressure_msl_mean"].notna()
    g = pd.DataFrame({**base, "gusts_max_today_kmh": W["wind_gusts_10m_max"],
                      "windy_tomorrow": np.where(nx["wind_gusts_10m_max"] >= 40, "windy", "calm")})
    tasks["gust_tomorrow"] = _cap(g[ok])
    t = pd.DataFrame({**base, "temp_max_change_24h_c": W["temperature_2m_max"] - pv["temperature_2m_max"],
                      "cooldown_tomorrow": np.where(nx["temperature_2m_max"] <= W["temperature_2m_max"] - 2, "cooler", "not")})
    tasks["cooldown_tomorrow"] = _cap(t[ok])

    O = _cached("ozone", _ozone)
    M = W.merge(O, on=["city", "date"]).sort_values(["city", "date"]).reset_index(drop=True)
    n2 = M.groupby("city").shift(-1)
    o = pd.DataFrame({"abs_latitude": M["latitude"].abs(), "month": _month(M["date"]),
                      "ozone_max_today": M["ozone_max"], "no2_mean_today": M["no2_mean"],
                      "temp_max_today_c": M["temperature_2m_max"], "temp_max_tomorrow_c": n2["temperature_2m_max"],
                      "solar_radiation_tomorrow_mj_m2": n2["shortwave_radiation_sum"],
                      "cloud_cover_tomorrow_pct": n2["cloud_cover_mean"], "wind_max_tomorrow_kmh": n2["wind_speed_10m_max"],
                      "humidity_tomorrow_pct": n2["relative_humidity_2m_mean"],
                      "ozone_high_tomorrow": np.where(n2["ozone_max"] > 100, "high", "ok")})
    tasks["ozone_tomorrow"] = _cap(o[n2["ozone_max"].notna()])

    S = _cached("marine", _marine).sort_values(["site", "date"]).reset_index(drop=True)
    ns, ps = S.groupby("site").shift(-1), S.groupby("site").shift(1)
    w = pd.DataFrame({"abs_latitude": S["latitude"].abs(), "month": _month(S["date"]),
                      "wave_height_max_today_m": S["wave_height_max"], "swell_height_max_today_m": S["swell_wave_height_max"],
                      "wind_wave_height_max_today_m": S["wind_wave_height_max"], "wave_period_max_today_s": S["wave_period_max"],
                      "wave_height_change_24h_m": S["wave_height_max"] - ps["wave_height_max"],
                      "wind_max_today_kmh": S["wind_speed_10m_max"], "wind_max_tomorrow_kmh": ns["wind_speed_10m_max"],
                      "gusts_max_tomorrow_kmh": ns["wind_gusts_10m_max"],
                      "pressure_change_24h_hpa": S["pressure_msl_mean"] - ps["pressure_msl_mean"],
                      "rough_sea_tomorrow": np.where(ns["wave_height_max"] >= 2.5, "rough", "moderate")})
    tasks["waves_tomorrow"] = _cap(w[ns["wave_height_max"].notna() & ps["wave_height_max"].notna()])

    R = _cached("rivers", _rivers).sort_values(["river", "date"]).reset_index(drop=True)
    gr = R.groupby("river")
    q, q1, q3, qn = R["river_discharge"], gr["river_discharge"].shift(1), gr["river_discharge"].shift(3), gr["river_discharge"].shift(-1)
    p3 = gr["precipitation_sum"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    p7 = gr["precipitation_sum"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    r = pd.DataFrame({"abs_latitude": R["latitude"].abs(), "month": _month(R["date"]),
                      "discharge_today_m3s": q, "discharge_change_1d_pct": 100 * (q / q1 - 1),
                      "discharge_change_3d_pct": 100 * (q / q3 - 1), "precip_today_mm": R["precipitation_sum"],
                      "precip_last3d_mm": p3, "precip_last7d_mm": p7,
                      "precip_tomorrow_mm": gr["precipitation_sum"].shift(-1), "temp_max_c": R["temperature_2m_max"],
                      "river_rising_tomorrow": np.where(qn > q * 1.01, "rising", "not_rising")})
    tasks["river_tomorrow"] = _cap(r[qn.notna() & (q > 1)].replace([np.inf, -np.inf], np.nan))

    E = _cached("quakes", _quakes)
    t = pd.to_datetime(E["time_ms"], unit="ms", utc=True)
    e = pd.DataFrame({"magnitude": E["mag"], "depth_km": E["depth_km"], "latitude": E["latitude"], "longitude": E["longitude"],
                      "n_stations": E["nst"], "azimuthal_gap_deg": E["gap"], "nearest_station_deg": E["dmin"],
                      "utc_hour": t.dt.hour, "felt_reported": np.where(E["felt"] > 0, "felt", "not_felt")})
    tasks["quake_felt"] = _cap(e)

    H = _cached("hn", _hn)
    ct = pd.to_datetime(H["created_at_i"], unit="s", utc=True)
    dom = H["url"].fillna("").str.extract(r"https?://(?:www\.)?([^/]+)")[0].fillna("")
    kinds = [("github", r"github\.com|gitlab"), ("arxiv_paper", r"arxiv\.org|\.pdf|acm\.org|nature\.com|science\.org"),
             ("big_news", r"nytimes|bbc\.|reuters|bloomberg|theguardian|wsj\.com|ft\.com|apnews|cnbc|washingtonpost"),
             ("blog_platform", r"substack|medium\.com|wordpress|blogspot|dev\.to"), ("video", r"youtube|youtu\.be|vimeo")]
    kind = pd.Series("other_site", index=H.index)
    for k, pat in kinds:
        kind[dom.str.contains(pat, regex=True) & (kind == "other_site")] = k
    kind[H["url"].fillna("") == ""] = "text_post"
    title = H["title"].fillna("")
    h = pd.DataFrame({"is_show_hn": title.str.startswith("Show HN").astype(int),
                      "is_ask_hn": title.str.startswith("Ask HN").astype(int),
                      "link_kind": kind, "title_words": title.str.split().str.len(),
                      "title_has_number": title.str.contains(r"\d").astype(int),
                      "title_has_question": title.str.contains(r"\?").astype(int),
                      "title_has_year_or_pdf_tag": title.str.contains(r"\((?:19|20)\d\d\)|\[pdf\]", flags=re.I).astype(int),
                      "utc_hour": ct.dt.hour, "weekday_mon0": ct.dt.weekday,
                      "popular": np.where(H["points"] >= 20, "popular", "not")})
    tasks["hn_popular"] = _cap(h)

    F = _cached("fx", _fx).sort_values(["ccy", "date"]).reset_index(drop=True)
    gf = F.groupby("ccy")["rate"]
    lr = np.log(F["rate"])
    ret = lambda k: 100 * (lr - np.log(gf.shift(k)))  # noqa: E731
    r1 = ret(1)
    vol = r1.groupby(F["ccy"]).transform(lambda s: s.rolling(20, min_periods=20).std())
    nxt = 100 * (np.log(gf.shift(-1)) - lr)
    fx = pd.DataFrame({"ret_1d_pct": r1, "ret_5d_pct": ret(5), "ret_20d_pct": ret(20), "vol_20d_pct": vol,
                       "weekday_mon0": pd.to_datetime(F["date"]).dt.weekday,
                       "emerging_market": F["ccy"].isin(["TRY", "ZAR", "MXN", "BRL", "INR", "CNY", "KRW", "THB", "IDR", "HUF", "PLN"]).astype(int),
                       "eur_up_tomorrow": np.where(nxt > 0, "up", "down")})
    fx = fx[(pd.to_datetime(F["date"]) >= START) & nxt.notna()]
    tasks["fx_control"] = _cap(fx)
    return tasks


DESCRIPTIONS = {
    "gust_tomorrow": "Daily weather (reanalysis) for 28 cities worldwide, July-November 2026. Predict whether tomorrow's "
                     "maximum wind gust at the same place reaches 40 km/h (strong wind), from today's weather: absolute latitude, "
                     "month, temperatures, precipitation, humidity, dew point, sea-level pressure and its 24 h change, cloud "
                     "cover, max wind and gusts, dominant wind direction (degrees) and solar radiation.",
    "cooldown_tomorrow": "Daily weather (reanalysis) for 28 cities worldwide, July-November 2026. Predict whether tomorrow's "
                         "maximum temperature will be at least 2 C lower than today's (e.g. a cold front passing), from today's "
                         "weather: absolute latitude, month, temperatures and today's change in max temperature, precipitation, "
                         "humidity, dew point, sea-level pressure and its 24 h change, cloud cover, max wind, dominant wind "
                         "direction (degrees) and solar radiation.",
    "ozone_tomorrow": "Air quality (CAMS model) and weather for 28 cities worldwide, July-November 2026. Predict whether "
                      "tomorrow's maximum hourly ozone will exceed 100 ug/m3, from today's max ozone and mean NO2, today's max "
                      "temperature, and tomorrow's forecast max temperature, solar radiation, cloud cover, max wind and humidity. "
                      "Absolute latitude and month are also given.",
    "waves_tomorrow": "Ocean forecast-model data for 24 offshore points around the world, July-November 2026. Predict whether "
                      "tomorrow's maximum significant wave height will reach 2.5 m (rough sea), from today's max wave, swell and "
                      "wind-wave heights, max wave period, the 24 h change in wave height, today's and tomorrow's max wind, "
                      "tomorrow's max gusts and the 24 h pressure change. Absolute latitude and month are also given.",
    "river_tomorrow": "Modelled river discharge (GloFAS) and local weather at 24 points on large rivers around the world, "
                      "July-November 2026. Predict whether tomorrow's discharge will be more than 1% higher than today's, from "
                      "today's discharge (m3/s), its change over 1 and 3 days (%), local precipitation today, over the last 3 "
                      "and 7 days, and tomorrow, max temperature, absolute latitude and month.",
    "quake_felt": "USGS catalogue of magnitude >= 2.5 earthquakes worldwide, July-November 2026. Predict whether at least "
                  "one person submitted a 'Did You Feel It?' report for the event, from magnitude, depth (km), latitude, "
                  "longitude, number of recording stations, azimuthal gap (degrees), distance to the nearest station "
                  "(degrees) and UTC hour.",
    "hn_popular": "Hacker News stories posted July-November 2026 that received at least 3 points. Predict whether a story "
                  "reached 20 points, from whether it is a Show HN or Ask HN, the kind of link (github, paper, big news "
                  "site, blog platform, video, text post, other), title length in words, whether the title contains a "
                  "number, a question mark or a (year)/[pdf] tag, and the UTC hour and weekday it was posted.",
    "fx_control": "ECB reference exchange rates of the euro against 24 currencies, July-November 2026. Predict whether the "
                  "euro will rise against the currency on the next business day, from the last 1, 5 and 20-day log returns "
                  "(%), 20-day volatility, weekday and whether the currency is an emerging-market one.",
}
TARGETS = {"gust_tomorrow": "windy_tomorrow", "cooldown_tomorrow": "cooldown_tomorrow", "ozone_tomorrow": "ozone_high_tomorrow",
           "waves_tomorrow": "rough_sea_tomorrow", "river_tomorrow": "river_rising_tomorrow", "quake_felt": "felt_reported",
           "hn_popular": "popular", "fx_control": "eur_up_tomorrow"}


def load_more(name: str):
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
        print(f"{k:18s} {df.shape} {df[TARGETS[k]].value_counts(normalize=True).round(3).to_dict()}")
