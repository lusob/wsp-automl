import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    oz = df["ozone_today"]
    wt = df["wind_max_today_kmh"]
    wn = df["wind_max_tomorrow_kmh"]
    pn = df["precip_tomorrow_mm"]
    lat = df["abs_latitude"]
    hum = df["humidity_tomorrow_pct"]
    temp = df["temp_max_tomorrow_c"]

    # --- high ---
    out["high__pm25_above_15"] = (pm25 > 15).astype(int)
    out["high__pm25_very_high"] = (pm25 > 25).astype(int)
    out["high__pm25_near_and_calm"] = ((pm25 > 11) & (wn < 13)).astype(int)
    out["high__high_no2_urban"] = ((no2 > 25) & (pm25 > 9)).astype(int)
    out["high__tropical_city"] = ((lat < 30) & (pm25 > 12) & (temp > 25)).astype(int)
    out["high__stagnant_tomorrow"] = ((wn < 11) & (pn < 2) & (pm25 > 8)).astype(int)
    out["high__coarse_load_high"] = (pm10 > 30).astype(int)

    # --- ok ---
    out["ok__pm25_low"] = (pm25 < 9).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 5).astype(int)
    out["ok__windy_tomorrow"] = ((wn > 20) & (pm25 < 20)).astype(int)
    out["ok__rain_washout"] = ((pn > 5) & (wn > 15) & (pm25 < 20)).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 15) & (no2 < 30)).astype(int)
    out["ok__windy_today_low_pm"] = ((wt > 20) & (pm25 < 12)).astype(int)
    out["ok__cool_humid_low_pm"] = ((temp < 21) & (hum > 75) & (pm25 < 12)).astype(int)
    return out
