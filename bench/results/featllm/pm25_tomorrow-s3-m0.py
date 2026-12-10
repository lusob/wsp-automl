import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    oz = df["ozone_today"]
    wt = df["wind_max_tomorrow_kmh"]
    w0 = df["wind_max_today_kmh"]
    pt = df["precip_tomorrow_mm"]
    p0 = df["precip_today_mm"]
    hum = df["humidity_tomorrow_pct"]
    temp = df["temp_max_tomorrow_c"]

    # ---- evidence for 'high' (tomorrow PM2.5 > 15) ----
    out["high__pm25_today_above_guideline"] = (pm25 > 15).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 30).astype(int)
    out["high__pm10_elevated"] = (pm10 > 20).astype(int)
    out["high__no2_traffic_pollution"] = (no2 > 25).astype(int)
    out["high__stagnant_dry_tomorrow"] = ((wt < 13) & (pt < 1) & (pm25 > 10)).astype(int)
    out["high__near_threshold_calm"] = ((pm25 > 12) & (wt < 18) & (pt < 5)).astype(int)
    out["high__winter_inversion_season"] = ((df["month"] >= 10) & (df["abs_latitude"] > 25) & (pm25 > 10) & (wt < 15)).astype(int)
    out["high__low_ozone_titration"] = ((oz < 20) & (no2 > 20)).astype(int)

    # ---- evidence for 'ok' ----
    out["ok__pm25_today_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_today_very_low"] = (pm25 < 6).astype(int)
    out["ok__pm10_low"] = (pm10 < 13).astype(int)
    out["ok__windy_tomorrow"] = (wt > 20).astype(int)
    out["ok__heavy_rain_tomorrow"] = (pt > 15).astype(int)
    out["ok__washout_rain_and_wind"] = ((pt > 5) & (wt > 15)).astype(int)
    out["ok__windy_rainy_today"] = ((w0 > 20) & (p0 > 5)).astype(int)
    out["ok__clean_high_latitude"] = ((df["abs_latitude"] > 45) & (no2 < 15) & (pm25 < 12)).astype(int)
    return out
