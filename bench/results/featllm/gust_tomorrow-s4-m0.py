import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]

    # windy evidence
    out["windy__gusts_high_today"] = (g >= 43).astype(int)
    out["windy__wind_max_strong"] = (w >= 20).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__big_pressure_change"] = (dp.abs() >= 5).astype(int)
    out["windy__lima_coastal_trades"] = (
        (df["abs_latitude"].between(11, 13)) & (df["wind_dir_deg"].between(140, 200)) & (g >= 40)
    ).astype(int)
    out["windy__highlat_rain_wind"] = (
        (df["abs_latitude"] >= 50) & (df["precip_today_mm"] >= 5) & (g >= 35)
    ).astype(int)
    out["windy__autumn_highlat_gusty"] = (
        (df["month"] >= 10) & (df["abs_latitude"] >= 30) & (g >= 35)
    ).astype(int)

    # calm evidence
    out["calm__gusts_low_today"] = (g < 33).astype(int)
    out["calm__wind_max_light"] = (w < 13).astype(int)
    out["calm__stable_pressure"] = (dp.abs() < 1.5).astype(int)
    out["calm__tropical_low_lat"] = ((df["abs_latitude"] < 10) & (g < 40)).astype(int)
    out["calm__summer_midlat"] = (
        (df["month"].isin([7, 8])) & (df["abs_latitude"].between(25, 45)) & (g < 40)
    ).astype(int)
    out["calm__high_pressure_light"] = ((p >= 1016) & (w < 18)).astype(int)
    out["calm__hot_dry"] = ((df["temp_max_c"] >= 33) & (df["humidity_mean_pct"] < 60)).astype(int)

    return out
