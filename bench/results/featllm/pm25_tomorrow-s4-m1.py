import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    w_tom = df["wind_max_tomorrow_kmh"]
    w_today = df["wind_max_today_kmh"]
    p_tom = df["precip_tomorrow_mm"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    ratio = pm25 / pm10.replace(0, np.nan)

    # --- high ---
    out["high__pm25_today_high"] = (pm25 > 18).astype(int)
    out["high__pm25_very_high"] = (pm25 > 40).astype(int)
    out["high__pm25_near_thresh_calm"] = ((pm25 > 12) & (w_tom < 13)).astype(int)
    out["high__high_no2_polluted"] = ((no2 > 25) & (pm25 > 12)).astype(int)
    out["high__fine_dominated_pm"] = ((ratio > 0.85) & (pm25 > 12)).astype(int)
    out["high__stagnant_humid"] = ((w_tom < 12) & (hum > 75) & (pm25 > 10)).astype(int)
    out["high__low_wind_both_days"] = ((w_today < 12) & (w_tom < 12) & (pm25 > 10)).astype(int)

    # --- ok ---
    out["ok__pm25_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__windy_tomorrow"] = (w_tom > 17).astype(int)
    out["ok__high_lat_clean"] = ((lat > 50) & (pm25 < 15)).astype(int)
    out["ok__low_no2"] = (no2 < 13).astype(int)
    out["ok__coarse_dominated"] = ((ratio < 0.6) & (pm25 < 15)).astype(int)
    out["ok__dry_windy_low_pm"] = ((w_tom > 14) & (p_tom < 1) & (pm25 < 15)).astype(int)
    return out
