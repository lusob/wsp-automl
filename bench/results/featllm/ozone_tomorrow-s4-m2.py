import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    o3 = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    td = df["temp_max_today_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # Evidence for 'high'
    out["high__persistence_very_high_o3"] = (o3 >= 140).astype(int)
    out["high__o3_above_threshold_today"] = (o3 >= 105).astype(int)
    out["high__o3_high_low_no2"] = ((o3 >= 100) & (no2 < 30)).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tt >= 28) & (sr >= 17)).astype(int)
    out["high__stagnant_warm"] = ((wind <= 12) & (tt >= 24) & (o3 >= 90)).astype(int)
    out["high__summer_midlat_warm"] = ((month <= 8) & (lat >= 35) & (tt >= 24) & (o3 >= 90)).astype(int)
    out["high__tropical_strong_sun_o3"] = ((lat < 25) & (sr >= 15) & (o3 >= 100)).astype(int)

    # Evidence for 'ok'
    out["ok__low_o3_today"] = (o3 < 85).astype(int)
    out["ok__cool_tomorrow"] = (tt < 18).astype(int)
    out["ok__low_solar"] = (sr < 10).astype(int)
    out["ok__windy_cloudy"] = ((wind >= 20) | ((cc >= 90) & (sr < 14))).astype(int)
    out["ok__high_latitude_autumn"] = ((lat >= 45) & (month >= 9)).astype(int)
    out["ok__no2_titration"] = ((no2 >= 40) & (o3 < 110)).astype(int)
    out["ok__cooling_trend"] = ((td - tt) >= 4).astype(int)
    out["ok__humid_overcast"] = ((hum >= 85) & (cc >= 85)).astype(int)

    return out
