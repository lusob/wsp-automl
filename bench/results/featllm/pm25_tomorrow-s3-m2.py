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
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # high: persistence and stagnation
    out["high__pm25_today_above_20"] = (pm25 > 20).astype(int)
    out["high__pm25_today_above_15"] = (pm25 > 15).astype(int)
    out["high__pm10_today_above_30"] = (pm10 > 30).astype(int)
    out["high__no2_high_pm_moderate"] = ((no2 > 35) & (pm25 > 10)).astype(int)
    out["high__calm_dry_tomorrow"] = ((wt < 12) & (pt.fillna(0) < 1) & (pm25 > 10)).astype(int)
    out["high__low_ozone_winter_smog"] = ((oz < 25) & (no2 > 30)).astype(int)
    out["high__pm_near_threshold_no_rain"] = ((pm25 > 12) & (pt.fillna(0) < 4) & (wt < 18)).astype(int)

    # ok: clean air persistence and scavenging
    out["ok__pm25_today_below_8"] = (pm25 < 8).astype(int)
    out["ok__pm25_today_below_12"] = (pm25 < 12).astype(int)
    out["ok__pm10_today_below_12"] = (pm10 < 12).astype(int)
    out["ok__windy_tomorrow"] = (wt > 20).astype(int)
    out["ok__heavy_rain_tomorrow"] = (pt > 10) & (pm25 < 25)
    out["ok__heavy_rain_tomorrow"] = out["ok__heavy_rain_tomorrow"].astype(int)
    out["ok__low_no2_low_pm"] = ((no2 < 15) & (pm25 < 12)).astype(int)
    out["ok__high_lat_summer_clean"] = ((lat > 45) & month.between(7, 9) & (pm25 < 12)).astype(int)
    out["ok__humid_rainy_moderate_pm"] = ((hum > 85) & (pt > 5) & (pm25 < 25)).astype(int)

    return out
