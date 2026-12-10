import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    p = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    lat = df["abs_latitude"]
    hum = df["humidity_mean_pct"]
    cc = df["cloud_cover_pct"]
    pr = df["precip_today_mm"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    m = df["month"]

    # windy evidence
    out["windy__gusts_today_high"] = (g >= 45).astype(int)
    out["windy__wind_max_strong"] = (w >= 22).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__big_pressure_change"] = (dp.abs() >= 6).astype(int)
    out["windy__trade_wind_tropics"] = ((lat >= 10) & (lat <= 25) & (g >= 40)).astype(int)
    out["windy__midlat_autumn_storm"] = ((lat >= 30) & (m >= 10) & ((g >= 40) | (w >= 18))).astype(int)
    out["windy__wet_cloudy_breezy"] = ((pr >= 5) & (cc >= 75) & (g >= 35)).astype(int)

    # calm evidence
    out["calm__gusts_today_low"] = (g < 33).astype(int)
    out["calm__wind_max_light"] = (w < 13).astype(int)
    out["calm__high_stable_pressure"] = ((p >= 1015) & (dp.abs() < 3)).astype(int)
    out["calm__equatorial"] = (lat < 8).astype(int)
    out["calm__hot_humid_summer"] = ((tmin >= 22) & (hum >= 60)).astype(int)
    out["calm__clear_dry_light_wind"] = ((cc <= 30) & (w < 17)).astype(int)
    out["calm__no_rain_moderate_gust"] = ((pr < 1) & (g < 38)).astype(int)
    return out
