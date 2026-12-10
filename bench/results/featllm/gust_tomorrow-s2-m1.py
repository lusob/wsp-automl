import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    pc = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]

    # windy evidence
    out["windy__gusts_today_high"] = (g >= 40).astype(int)
    out["windy__gusts_today_moderate"] = ((g >= 34) & (g < 40)).astype(int)
    out["windy__wind_max_strong"] = (w >= 16).astype(int)
    out["windy__low_pressure"] = (p <= 1003).astype(int)
    out["windy__heavy_rain"] = (df["precip_today_mm"] >= 20).astype(int)
    out["windy__high_sun_and_wind"] = ((df["solar_radiation_mj_m2"] >= 24) & (w >= 12)).astype(int)
    out["windy__big_pressure_swing"] = (pc.abs() >= 6).astype(int) & (w >= 15).astype(int)

    # calm evidence
    out["calm__gusts_today_low"] = (g < 30).astype(int)
    out["calm__wind_max_weak"] = (w < 10).astype(int)
    out["calm__high_pressure"] = (p >= 1025).astype(int)
    out["calm__stable_pressure_light_wind"] = ((pc.abs() < 1.5) & (w < 12)).astype(int)
    out["calm__low_solar"] = (df["solar_radiation_mj_m2"] < 12).astype(int) & (w < 15).astype(int)
    out["calm__dry_clear_light"] = ((df["precip_today_mm"] < 0.5) & (df["cloud_cover_pct"] < 30) & (w < 12)).astype(int)
    out["calm__humid_foggy"] = ((df["humidity_mean_pct"] >= 90) & (w < 10)).astype(int)

    return out
