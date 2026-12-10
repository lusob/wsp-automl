import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    lat = df["abs_latitude"]
    hum = df["humidity_mean_pct"]
    precip = df["precip_today_mm"]
    cloud = df["cloud_cover_pct"]
    month = df["month"]

    # windy rules
    out["windy__high_gusts_today"] = (g >= 40).fillna(False).astype(int)
    out["windy__strong_mean_wind"] = (w >= 17).fillna(False).astype(int)
    out["windy__pressure_falling_fast"] = (dp <= -4).fillna(False).astype(int)
    out["windy__low_pressure_system"] = (p <= 1005).fillna(False).astype(int)
    out["windy__wet_stormy_day"] = ((precip >= 5) & (g >= 30)).fillna(False).astype(int)
    out["windy__midlat_autumn_breezy"] = ((lat >= 30) & (month >= 10) & (g >= 35)).fillna(False).astype(int)
    out["windy__moderate_gusts_humid"] = ((g >= 32) & (hum >= 75)).fillna(False).astype(int)

    # calm rules
    out["calm__low_gusts_today"] = (g < 30).fillna(False).astype(int)
    out["calm__light_wind"] = (w < 10).fillna(False).astype(int)
    out["calm__high_pressure"] = (p >= 1020).fillna(False).astype(int)
    out["calm__stable_pressure"] = (dp.abs() <= 1).fillna(False).astype(int)
    out["calm__clear_dry_day"] = ((cloud <= 30) & (precip < 0.5)).fillna(False).astype(int)
    out["calm__dry_air"] = (hum <= 60).fillna(False).astype(int)
    out["calm__pressure_rising_after_front"] = (dp >= 4).fillna(False).astype(int)
    return out
