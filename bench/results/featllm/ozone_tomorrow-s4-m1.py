import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # high-ozone evidence
    out["high__persistence_ozone_gt110"] = (oz > 110).astype(int)
    out["high__very_high_ozone_gt150"] = (oz > 150).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tt >= 30) & (sr >= 18)).astype(int)
    out["high__ozone_near_thresh_and_warm"] = ((oz >= 90) & (tt >= 28)).astype(int)
    out["high__strong_sun_low_wind"] = ((sr >= 20) & (wind <= 13)).astype(int)
    out["high__summer_midlat_warm"] = ((month <= 8) & (lat >= 35) & (tt >= 24) & (oz >= 90)).astype(int)
    out["high__tropical_warm_elevated_ozone"] = ((lat < 30) & (tt >= 28) & (oz >= 100)).astype(int)

    # ok (low-ozone) evidence
    out["ok__low_ozone_today"] = (oz < 70).astype(int)
    out["ok__cool_tomorrow"] = (tt < 20).astype(int)
    out["ok__low_solar"] = (sr < 10).astype(int)
    out["ok__high_latitude_autumn"] = ((lat >= 50) & (month >= 9)).astype(int)
    out["ok__windy_humid"] = ((wind >= 20) | (hum >= 88)).astype(int)
    out["ok__cooling_trend"] = ((df["temp_max_today_c"] - tt) >= 4).astype(int)
    out["ok__high_no2_titration_moderate_ozone"] = ((no2 >= 40) & (oz < 100)).astype(int)
    out["ok__overcast_moderate_ozone"] = ((cc >= 85) & (oz < 110)).astype(int)

    return out
