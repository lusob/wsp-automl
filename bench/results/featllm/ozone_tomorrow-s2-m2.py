import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # Evidence for 'high'
    out["high__persistence_very_high_today"] = (oz >= 140).astype(int)
    out["high__elevated_today_sunny_tomorrow"] = ((oz >= 100) & (sr >= 20)).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tt >= 30) & (sr >= 18) & (cc <= 50)).astype(int)
    out["high__tropical_subtropical_strong_sun"] = ((lat <= 36) & (sr >= 24) & (oz >= 75)).astype(int)
    out["high__polluted_with_precursors"] = ((oz >= 120) & (no2 >= 20)).astype(int)
    out["high__low_lat_moderate_ozone_warm"] = ((lat <= 25) & (oz >= 90) & (tt >= 23)).astype(int)

    # Evidence for 'ok'
    out["ok__low_ozone_today"] = (oz < 70).astype(int)
    out["ok__high_latitude"] = (lat >= 50).astype(int)
    out["ok__dark_tomorrow"] = (sr < 12).astype(int)
    out["ok__cool_tomorrow"] = (tt < 20).astype(int)
    out["ok__cloudy_humid_tomorrow"] = ((cc >= 85) & (hum >= 78)).astype(int)
    out["ok__windy_ventilated"] = ((wind >= 20) & (oz < 120)).astype(int)
    out["ok__late_season_midlat"] = ((month >= 10) & (lat >= 30) & (oz < 100)).astype(int)

    return out
