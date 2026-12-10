import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    pc = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    cc = df["cloud_cover_pct"]
    pr = df["precip_today_mm"]
    rh = df["humidity_mean_pct"]
    sr = df["solar_radiation_mj_m2"]
    lat = df["abs_latitude"]

    # windy evidence
    out["windy__gusts_high_today"] = (g >= 42).astype(int)
    out["windy__wind_max_high"] = (w >= 16).astype(int)
    out["windy__gusts_moderate_and_sunny"] = ((g >= 35) & (sr >= 22)).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__heavy_rain_storm"] = ((pr >= 20) & (g >= 30)).astype(int)
    out["windy__tropical_trade_wind"] = ((lat <= 15) & (g >= 35)).astype(int)
    out["windy__pressure_rising_strongly_windy"] = ((pc.abs() >= 2) & (w >= 18)).astype(int)

    # calm evidence
    out["calm__gusts_low_today"] = (g < 30).astype(int)
    out["calm__wind_max_low"] = (w < 10).astype(int)
    out["calm__high_pressure"] = (p >= 1025).astype(int)
    out["calm__stable_pressure_light_wind"] = ((pc.abs() < 1.5) & (w < 12)).astype(int)
    out["calm__overcast_humid_low_sun"] = ((cc >= 85) & (rh >= 80) & (sr < 12)).astype(int)
    out["calm__clear_dry_season_light"] = ((cc <= 20) & (g < 35) & (pr <= 0.1)).astype(int)
    out["calm__cool_damp_highlat"] = ((lat >= 50) & (df["temp_max_c"] < 16) & (w < 15)).astype(int)

    return out
