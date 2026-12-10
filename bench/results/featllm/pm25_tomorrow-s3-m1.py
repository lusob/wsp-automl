import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    oz = df["ozone_today"]
    wt = df["wind_max_today_kmh"]
    wtm = df["wind_max_tomorrow_kmh"]
    pt = df["precip_today_mm"]
    ptm = df["precip_tomorrow_mm"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # ---- high ----
    out["high__pm25_well_above"] = (pm25 > 20).astype(int)
    out["high__pm25_above_guideline"] = (pm25 > 15).astype(int)
    out["high__pm10_high"] = (pm10 > 30).astype(int)
    out["high__no2_polluted_urban"] = (no2 > 35).astype(int)
    out["high__stagnant_tomorrow"] = ((wtm < 12) & (pm25 > 10)).astype(int)
    out["high__near_threshold_dry_calm"] = (
        (pm25 > 12) & (ptm < 2) & (wtm < 16)
    ).astype(int)
    out["high__tropical_humid_moderate_pm"] = (
        (lat < 10) & (pm25 > 14) & (hum > 80)
    ).astype(int)
    out["high__low_ozone_winter_inversion"] = (
        (oz < 25) & (pm25 > 12) & (lat > 35)
    ).astype(int)

    # ---- ok ----
    out["ok__pm25_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__windy_tomorrow"] = ((wtm > 20) & (pm25 < 25)).astype(int)
    out["ok__rain_washout_tomorrow"] = ((ptm > 10) & (pm25 < 25)).astype(int)
    out["ok__clean_low_no2_pm10"] = ((no2 < 15) & (pm10 < 15)).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 12)).astype(int)
    out["ok__windy_today_low_pm"] = ((wt > 18) & (pm25 < 15)).astype(int)
    out["ok__rain_today_low_pm"] = ((pt > 5) & (pm25 < 12)).astype(int)
    return out
