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
    rain = df["precip_today_mm"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]

    # windy rules
    out["windy__high_gusts_today"] = (g >= 45).astype(int)
    out["windy__pressure_falling_fast"] = (dp <= -4).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__strong_sustained_wind"] = (w >= 17).astype(int)
    out["windy__rainy_moderate_gusts"] = ((rain >= 1) & (g >= 30)).astype(int)
    out["windy__low_lat_monsoon_gusty"] = ((lat <= 20) & (g >= 32) & (hum >= 75)).astype(int)
    out["windy__humid_gusty"] = ((hum >= 78) & (g >= 35)).astype(int)

    # calm rules
    out["calm__weak_gusts_today"] = (g < 30).astype(int)
    out["calm__weak_wind"] = (w < 10).astype(int)
    out["calm__high_pressure"] = (p >= 1020).astype(int)
    out["calm__pressure_rising"] = (dp >= 2).astype(int)
    out["calm__dry_air"] = (hum <= 60).astype(int)
    out["calm__no_rain_light_gusts"] = ((rain.fillna(0) < 0.5) & (g < 35)).astype(int)
    out["calm__large_diurnal_range"] = ((tmax - tmin) >= 12).astype(int)

    return out
