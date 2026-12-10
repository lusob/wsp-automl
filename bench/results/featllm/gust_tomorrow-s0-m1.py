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
    cc = df["cloud_cover_pct"]
    pr = df["precip_today_mm"]
    rad = df["solar_radiation_mj_m2"]

    # windy evidence
    out["windy__high_gusts_today"] = (g >= 40).astype(int)
    out["windy__strong_wind_today"] = (w >= 17).astype(int)
    out["windy__pressure_falling"] = (dp <= -4).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__rainy_humid_front"] = ((pr >= 2) & (hum >= 75) & (dp < 0)).astype(int)
    out["windy__humid_tropical_gusty"] = ((lat < 25) & (hum >= 75) & (g >= 32)).astype(int)
    out["windy__autumn_midlat_storm"] = ((lat >= 30) & (df["month"] >= 10) & (g >= 40)).astype(int)

    # calm evidence
    out["calm__low_gusts_today"] = (g < 30).astype(int)
    out["calm__light_wind"] = (w < 10).astype(int)
    out["calm__high_pressure"] = (p >= 1020).astype(int)
    out["calm__pressure_rising"] = (dp >= 2).astype(int)
    out["calm__clear_dry"] = ((cc <= 30) & (pr < 0.5)).astype(int)
    out["calm__dry_air"] = (hum <= 60).astype(int)
    out["calm__summer_midlat"] = ((lat >= 35) & (df["month"] <= 8) & (g < 35)).astype(int)
    out["calm__low_radiation_stable"] = ((rad < 12) & (dp >= 0) & (g < 40)).astype(int)
    return out
