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

    # windy evidence
    out["windy__gusts_high_today"] = (g >= 44).astype(int)
    out["windy__wind_max_strong"] = (w >= 17).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__high_lat_autumn"] = ((lat >= 50) & (df["month"] >= 9)).astype(int)
    out["windy__tropical_trade_gusty"] = ((lat <= 15) & (g >= 40)).astype(int)
    out["windy__strong_pressure_gradient"] = (dp.abs() >= 6).astype(int)
    out["windy__wet_cloudy_gusty"] = ((pr >= 1) & (cc >= 75) & (g >= 37)).astype(int)

    # calm evidence
    out["calm__gusts_low_today"] = (g < 35).astype(int)
    out["calm__wind_max_weak"] = (w < 12).astype(int)
    out["calm__high_stable_pressure"] = ((p >= 1013) & (dp.abs() < 2) & (g < 40)).astype(int)
    out["calm__hot_dry_continental"] = ((tmax >= 33) & (hum < 70)).astype(int)
    out["calm__large_diurnal_range_clear"] = (((tmax - tmin) >= 10) & (cc < 40)).astype(int)
    out["calm__humid_tropical_low_wind"] = ((lat <= 20) & (hum >= 80) & (w < 16)).astype(int)
    out["calm__extreme_storm_passing"] = ((dp <= -10) & (g >= 80)).astype(int)
    return out
