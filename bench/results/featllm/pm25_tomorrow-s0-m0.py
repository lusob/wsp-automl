import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    oz = df["ozone_today"]
    wt = df["wind_max_tomorrow_kmh"]
    wd = df["wind_max_today_kmh"]
    pt = df["precip_tomorrow_mm"]
    lat = df["abs_latitude"]
    hum = df["humidity_tomorrow_pct"]
    temp = df["temp_max_tomorrow_c"]
    ratio = pm25 / pm10.replace(0, np.nan)

    # high rules
    out["high__pm25_today_high"] = (pm25 > 16.5).astype(int)
    out["high__pm25_very_high"] = (pm25 > 25).astype(int)
    out["high__no2_polluted"] = (no2 > 20).astype(int)
    out["high__stagnant_tomorrow"] = ((wt < 11) & (pm25 > 12)).astype(int)
    out["high__fine_fraction_humid"] = ((ratio > 0.75) & (pm25 > 13) & (hum > 70)).astype(int)
    out["high__dry_hot_urban"] = ((pt < 0.5) & (temp > 27) & (pm25 > 13) & (no2 > 15)).astype(int)
    out["high__low_wind_both_days"] = ((wd < 12) & (wt < 12) & (pm25 > 10)).astype(int)

    # ok rules
    out["ok__pm25_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__clean_no2"] = (no2 < 8).astype(int)
    out["ok__windy_tomorrow"] = ((wt > 20) & (pm25 < 16)).astype(int)
    out["ok__high_latitude"] = (lat > 50).astype(int)
    out["ok__coarse_dominated"] = ((ratio < 0.5) & (pm25 < 16)).astype(int)
    out["ok__rain_washout"] = ((pt > 5) & (pm25 < 16) & (no2 < 15)).astype(int)
    return out
