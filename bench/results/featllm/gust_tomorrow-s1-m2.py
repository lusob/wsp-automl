import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    lat = df["abs_latitude"]

    # windy evidence
    out["windy__high_gusts_today"] = (g >= 45).astype(int)
    out["windy__strong_wind_today"] = (w >= 22).astype(int)
    out["windy__big_pressure_change"] = (dp.abs() >= 4).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__highlat_autumn_storm"] = ((lat >= 40) & (df["month"] >= 10) & (g >= 40)).astype(int)
    out["windy__wet_overcast_gusty"] = ((df["cloud_cover_pct"] >= 60) & (g >= 38)).astype(int)
    out["windy__very_high_gusts"] = (g >= 52).astype(int)

    # calm evidence
    out["calm__low_gusts_today"] = (g < 36).astype(int)
    out["calm__light_wind"] = (w < 12).astype(int)
    out["calm__stable_pressure"] = (dp.abs() < 1.5).astype(int)
    out["calm__equatorial"] = (lat < 10).astype(int)
    out["calm__hot_sunny_summer"] = ((df["temp_max_c"] >= 30) & (df["month"] <= 8)).astype(int)
    out["calm__tropical_humid_lowwind"] = ((df["humidity_mean_pct"] >= 80) & (df["dew_point_c"] >= 20) & (w < 15)).astype(int)
    out["calm__high_pressure"] = ((p >= 1020) & (dp.abs() < 3)).astype(int)
    return out
