import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    lat = df["abs_latitude"]
    m = df["month"]
    hum = df["humidity_mean_pct"]
    precip = df["precip_today_mm"]
    tmax = df["temp_max_c"]
    cloud = df["cloud_cover_pct"]
    solar = df["solar_radiation_mj_m2"]

    # windy rules
    out["windy__high_gusts_today"] = (g >= 45).astype(int)
    out["windy__strong_sustained_wind"] = (w >= 22).astype(int)
    out["windy__big_pressure_swing"] = (dp.abs() >= 4).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__autumn_midlat_moderate_gusts"] = (
        (m >= 10) & (lat >= 30) & (g >= 40)
    ).astype(int)
    out["windy__high_lat_cool_breezy"] = (
        (lat >= 45) & (tmax <= 15) & (g >= 35)
    ).astype(int)
    out["windy__wet_stormy"] = (
        (precip >= 2) & (w >= 16) & (cloud >= 60)
    ).astype(int)

    # calm rules
    out["calm__low_gusts_today"] = (g < 35).astype(int)
    out["calm__weak_sustained_wind"] = (w < 13).astype(int)
    out["calm__stable_pressure"] = (dp.abs() < 1.5).astype(int)
    out["calm__tropical_low_lat"] = ((lat < 10) & (g < 45)).astype(int)
    out["calm__hot_summer_day"] = ((tmax >= 30) & (m <= 9)).astype(int)
    out["calm__high_pressure_ridge"] = ((p >= 1022) & (dp.abs() < 3)).astype(int)
    out["calm__sunny_dry"] = (
        (solar >= 20) & (precip < 0.5) & (hum < 70)
    ).astype(int)

    return out
