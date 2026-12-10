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
    temp = df["temp_max_tomorrow_c"]

    # --- high ---
    out["high__pm25_today_above_15"] = (pm25 > 15).fillna(False).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 25).fillna(False).astype(int)
    out["high__low_wind_tomorrow_pm25_moderate"] = ((wt < 12) & (pm25 > 11)).fillna(False).astype(int)
    out["high__high_no2_polluted"] = ((no2 > 25) & (pm25 > 10)).fillna(False).astype(int)
    out["high__tropical_humid_moderate_pm"] = ((lat < 25) & (hum > 70) & (pm25 > 12)).fillna(False).astype(int)
    out["high__hot_stagnant_ozone"] = ((oz > 70) & (temp > 27) & (pm25 > 11) & (wt < 20)).fillna(False).astype(int)
    out["high__pm10_high"] = (pm10 > 25).fillna(False).astype(int)

    # --- ok ---
    out["ok__pm25_today_low"] = (pm25 < 9).fillna(False).astype(int)
    out["ok__pm25_today_below_12"] = (pm25 < 12).fillna(False).astype(int)
    out["ok__windy_tomorrow"] = (wt > 18).fillna(False).astype(int)
    out["ok__rain_washout_tomorrow"] = ((pt > 5) & (pm25 < 18) & (wt > 15)).fillna(False).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 15)).fillna(False).astype(int)
    out["ok__cool_tomorrow"] = ((temp < 15) & (pm25 < 15)).fillna(False).astype(int)
    out["ok__low_no2_low_pm"] = ((no2 < 10) & (pm25 < 15)).fillna(False).astype(int)
    return out
