import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    lat = df["abs_latitude"]
    wind_t = df["wind_max_tomorrow_kmh"]
    precip_t = df["precip_tomorrow_mm"]
    precip_d = df["precip_today_mm"]
    hum_t = df["humidity_tomorrow_pct"]
    month = df["month"]

    # --- high ---
    out["high__pm25_today_over_18"] = (pm25 > 18).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 30).astype(int)
    out["high__pm25_near_limit_calm_tomorrow"] = ((pm25 > 14) & (wind_t < 12)).astype(int)
    out["high__high_no2_traffic"] = ((no2 > 30) & (pm25 > 12)).astype(int)
    out["high__dusty_pm10_dry"] = ((pm10 > 35) & (precip_t < 1)).astype(int)
    out["high__tropical_moderate_pm"] = ((lat < 10) & (pm25 > 14)).astype(int)
    out["high__autumn_winter_stagnation"] = (
        (month >= 10) & (pm25 > 13) & (wind_t < 16) & (precip_t < 2)
    ).astype(int)

    # --- ok ---
    out["ok__pm25_today_low"] = (pm25 < 12).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__windy_tomorrow"] = ((wind_t > 20) & (pm25 < 25)).astype(int)
    out["ok__rain_washout"] = (((precip_t > 5) | (precip_d > 10)) & (pm25 < 20) & (lat > 10)).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 60) & (pm25 < 15)).astype(int)
    out["ok__low_no2_moderate_pm"] = ((no2 < 15) & (pm25 < 16) & (lat > 10)).astype(int)
    out["ok__dry_hot_low_pm"] = ((hum_t < 50) & (pm25 < 12)).astype(int)
    return out
