import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    o3 = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    t0 = df["temp_max_today_c"]
    t1 = df["temp_max_tomorrow_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # Evidence for "high"
    out["high__persistent_ozone"] = (o3 >= 105).astype(int)
    out["high__hot_sunny_tomorrow"] = ((t1 >= 27) & (sr >= 20) & (cc <= 40)).astype(int)
    out["high__very_hot_dry"] = ((t1 >= 30) & (hum <= 60)).astype(int)
    out["high__near_threshold_warming"] = ((o3 >= 88) & (t1 >= t0 - 0.5)).astype(int)
    out["high__stagnant_polluted"] = ((wind <= 12) & (no2 >= 15) & (o3 >= 70)).astype(int)
    out["high__strong_sun_low_wind"] = ((sr >= 22) & (wind <= 17) & (o3 >= 80)).astype(int)

    # Evidence for "ok"
    out["ok__low_ozone_today"] = (o3 < 75).astype(int)
    out["ok__cool_tomorrow"] = (t1 < 18).astype(int)
    out["ok__weak_sun"] = (sr < 12).astype(int)
    out["ok__overcast_humid"] = ((cc >= 75) & (hum >= 80)).astype(int)
    out["ok__windy"] = (wind >= 20).astype(int)
    out["ok__high_lat_offseason"] = ((lat >= 50) & (df["month"] >= 9)).astype(int)
    out["ok__cooling_trend"] = ((t1 <= t0 - 3) & (o3 < 170)).astype(int)
    out["ok__humid_tropics"] = ((lat <= 15) & (hum >= 75)).astype(int)

    return out
