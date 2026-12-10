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

    # Evidence for 'high'
    out["high__ozone_today_high"] = (oz >= 110).astype(int)
    out["high__ozone_today_very_high"] = (oz >= 150).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tt >= 28) & (sr >= 17)).astype(int)
    out["high__strong_solar"] = (sr >= 18).astype(int)
    out["high__persistence_low_wind"] = ((oz >= 100) & (wind <= 15)).astype(int)
    out["high__summer_midlat_warm"] = (
        (month <= 8) & (lat >= 25) & (lat <= 55) & (tt >= 24)
    ).astype(int)
    out["high__clear_hot_dry"] = ((cc <= 40) & (tt >= 27) & (hum <= 75)).astype(int)

    # Evidence for 'ok'
    out["ok__ozone_today_low"] = (oz < 85).astype(int)
    out["ok__cold_tomorrow"] = (tt < 18).astype(int)
    out["ok__weak_solar"] = (sr < 10).astype(int)
    out["ok__windy"] = (wind >= 20).astype(int)
    out["ok__high_lat_autumn"] = ((lat >= 50) & (month >= 9)).astype(int)
    out["ok__cloudy_humid"] = ((cc >= 85) & (hum >= 80)).astype(int)
    out["ok__no2_titration_lowoz"] = ((no2 >= 40) & (oz < 100)).astype(int)
    out["ok__cooling_tomorrow"] = (
        (df["temp_max_tomorrow_c"] < df["temp_max_today_c"] - 3) & (oz < 120)
    ).astype(int)

    return out
