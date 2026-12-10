import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    o3 = df["ozone_today"]
    wt = df["wind_max_tomorrow_kmh"]
    wtd = df["wind_max_today_kmh"]
    pt = df["precip_tomorrow_mm"]
    hum = df["humidity_tomorrow_pct"]
    temp = df["temp_max_tomorrow_c"]
    lat = df["abs_latitude"]

    # ---- high ----
    out["high__pm25_today_above_15"] = (pm25 > 15).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 25).astype(int)
    out["high__high_no2_urban"] = (no2 > 25).astype(int)
    out["high__stagnant_tomorrow"] = ((wt < 12) & (pm25 > 10)).astype(int)
    out["high__fine_fraction_dominant"] = ((pm25 / pm10.replace(0, np.nan) > 0.75) & (pm25 > 12) & (no2 > 15)).astype(int)
    out["high__dry_calm_buildup"] = ((pt < 0.5) & (wt < wtd) & (pm25 > 12)).astype(int)
    out["high__humid_tropics_near_threshold"] = ((lat < 10) & (hum >= 75) & (pm25 > 13) & (no2 > 5)).astype(int)
    out["high__desert_hot_dusty"] = ((temp > 35) & (pm25 > 12) & (no2 > 15)).astype(int)

    # ---- ok ----
    out["ok__pm25_today_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__windy_tomorrow"] = ((wt >= 20) & (pm25 < 20)).astype(int)
    out["ok__rain_washout_tomorrow"] = ((pt >= 5) & (pm25 < 18) & (no2 < 15)).astype(int)
    out["ok__low_no2_clean"] = (no2 < 8).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 12)).astype(int)
    out["ok__coarse_dominated"] = ((pm25 / pm10.replace(0, np.nan) < 0.5) & (pm25 < 18)).astype(int)
    out["ok__wind_increasing"] = ((wt > wtd + 3) & (pm25 < 15)).astype(int)

    return out
