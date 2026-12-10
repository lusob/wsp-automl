import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    lat = df["abs_latitude"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]

    # windy rules
    out["windy__strong_gusts_today"] = (g >= 38).astype(int)
    out["windy__strong_sustained_wind"] = (w >= 17).astype(int)
    out["windy__pressure_falling_fast"] = (dp <= -3).astype(int)
    out["windy__pressure_rising_fast"] = (dp >= 5).astype(int)
    out["windy__midlat_breezy"] = ((lat >= 30) & (lat <= 65) & (g >= 32)).astype(int)
    out["windy__high_pressure_gradient"] = ((p >= 1025) & (g >= 35)).astype(int)
    out["windy__low_pressure_system"] = ((p <= 1005) & (lat >= 30)).astype(int)
    out["windy__late_season_midlat"] = ((df["month"] >= 10) & (lat >= 30) & (g >= 35)).astype(int)

    # calm rules
    out["calm__weak_gusts_today"] = (g < 30).astype(int)
    out["calm__light_wind"] = (w < 11).astype(int)
    out["calm__tropical_latitude"] = (lat < 15).astype(int)
    out["calm__humid_hot_tropics"] = ((df["dew_point_c"] >= 21) & (lat < 25)).astype(int)
    out["calm__steady_pressure"] = (dp.abs() < 1).astype(int)
    out["calm__summer_low_wind"] = ((df["month"].isin([7, 8])) & (g < 35)).astype(int)
    return out
