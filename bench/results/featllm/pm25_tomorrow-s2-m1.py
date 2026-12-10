import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    oz = df["ozone_today"]
    wt = df["wind_max_tomorrow_kmh"]
    pt = df["precip_tomorrow_mm"]
    lat = df["abs_latitude"]
    hum = df["humidity_tomorrow_pct"]

    # --- high ---
    out["high__pm25_above_15"] = (pm25 > 15).astype(int)
    out["high__pm25_very_high"] = (pm25 > 25).astype(int)
    out["high__pm10_high"] = (pm10 > 22).astype(int)
    out["high__tropical_moderate_pm"] = ((lat < 25) & (pm25 > 12)).astype(int)
    out["high__stagnant_tomorrow"] = ((wt < 12) & (pm25 > 10)).astype(int)
    out["high__polluted_no2"] = ((no2 > 25) & (pm25 > 10)).astype(int)
    out["high__dry_calm_moderate_pm"] = ((pt < 1) & (wt < 15) & (pm25 > 11)).astype(int)

    # --- ok ---
    out["ok__pm25_low"] = (pm25 < 9).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 5).astype(int)
    out["ok__pm10_low"] = (pm10 < 12).astype(int)
    out["ok__windy_tomorrow"] = ((wt > 18) & (pm25 < 15)).astype(int)
    out["ok__rain_washout"] = ((pt > 5) & (pm25 < 15)).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 15)).astype(int)
    out["ok__low_no2_low_pm"] = ((no2 < 12) & (pm25 < 12)).astype(int)
    out["ok__humid_cool_clean"] = ((hum > 80) & (df["temp_max_tomorrow_c"] < 20) & (pm25 < 12)).astype(int)

    return out
