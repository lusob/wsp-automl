import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    p = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    lat = df["abs_latitude"]
    cc = df["cloud_cover_pct"]
    pr = df["precip_today_mm"]
    rh = df["humidity_mean_pct"]
    sr = df["solar_radiation_mj_m2"]

    # windy evidence
    out["windy__high_gusts_today"] = (g >= 45).astype(int)
    out["windy__strong_mean_wind"] = (w >= 22).astype(int)
    out["windy__low_pressure"] = (p <= 1008).astype(int)
    out["windy__big_pressure_swing"] = (dp.abs() >= 4).astype(int)
    out["windy__highlat_cool_season_gusty"] = ((lat >= 35) & (df["month"] >= 10) & (g >= 38)).astype(int)
    out["windy__stormy_wet_cloudy"] = ((pr >= 2) & (cc >= 60) & (g >= 35)).astype(int)
    out["windy__moderate_gust_falling_pressure"] = ((g >= 38) & (dp <= -2)).astype(int)

    # calm evidence
    out["calm__low_gusts_today"] = (g < 35).astype(int)
    out["calm__light_mean_wind"] = (w < 12).astype(int)
    out["calm__high_pressure"] = (p >= 1020).astype(int)
    out["calm__stable_pressure"] = (dp.abs() < 1.5).astype(int)
    out["calm__tropical_low_lat"] = ((lat < 15) & (g < 40)).astype(int)
    out["calm__hot_sunny_summer"] = ((df["temp_max_c"] >= 30) & (sr >= 22)).astype(int)
    out["calm__dry_air_clear"] = ((rh < 60) & (cc < 50) & (w < 20)).astype(int)
    return out
