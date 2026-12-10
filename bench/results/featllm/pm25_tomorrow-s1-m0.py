import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    wind_t = df["wind_max_tomorrow_kmh"]
    wind_d = df["wind_max_today_kmh"]
    precip_t = df["precip_tomorrow_mm"]
    precip_d = df["precip_today_mm"]
    lat = df["abs_latitude"]
    month = df["month"]
    hum = df["humidity_tomorrow_pct"]

    # --- high: persistence and stagnation ---
    out["high__pm25_today_above_18"] = (pm25 > 18).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 30).astype(int)
    out["high__pm25_near_limit_calm"] = ((pm25 > 14.5) & (wind_t < 12)).astype(int)
    out["high__pm10_high"] = (pm10 > 40).astype(int)
    out["high__no2_high_calm"] = ((no2 > 30) & (wind_t < 18)).astype(int)
    out["high__tropical_hazy"] = ((lat < 8) & (pm25 > 14.5)).astype(int)
    out["high__autumn_pollution_season"] = (
        (month >= 10) & (pm25 > 15) & (wind_t < 20)
    ).astype(int)

    # --- ok: clean air and ventilation/washout ---
    out["ok__pm25_today_low"] = (pm25 < 12).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 7).astype(int)
    out["ok__windy_tomorrow"] = (wind_t >= 18).astype(int)
    out["ok__windy_today_and_tomorrow"] = ((wind_d >= 17) & (wind_t >= 16)).astype(int)
    out["ok__rain_washout"] = (
        ((precip_t >= 5) | (precip_d >= 5)) & (pm25 < 20) & (lat > 8)
    ).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 60) & (pm25 < 15)).astype(int)
    out["ok__low_no2_moderate_pm"] = ((no2 < 12) & (pm25 < 16) & (lat > 8)).astype(int)
    out["ok__humid_monsoon_clean"] = (
        (hum >= 75) & (precip_d > 2) & (pm25 < 15) & (lat > 8)
    ).astype(int)

    return out
