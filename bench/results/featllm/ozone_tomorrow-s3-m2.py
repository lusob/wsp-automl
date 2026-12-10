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
    month = df["month"]

    # --- evidence for 'high' ---
    out["high__ozone_today_very_high"] = (o3 >= 130).astype(int)
    out["high__ozone_today_elevated_warm"] = ((o3 >= 105) & (t1 >= 24)).astype(int)
    out["high__persistence_low_wind"] = ((o3 >= 90) & (wind <= 16)).astype(int)
    out["high__warming_trend_moderate_o3"] = ((o3 >= 85) & ((t1 - t0) >= 3)).astype(int)
    out["high__hot_sunny_polluted"] = ((t1 >= 28) & (sr >= 15) & (no2 >= 10) & (o3 >= 85)).astype(int)
    out["high__subtropical_urban_o3"] = ((lat >= 15) & (lat <= 32) & (o3 >= 90) & (t1 >= 25)).astype(int)
    out["high__clear_sky_precursors"] = ((cc <= 20) & (no2 >= 20) & (t1 >= 25)).astype(int)

    # --- evidence for 'ok' ---
    out["ok__ozone_today_low"] = (o3 < 85).astype(int)
    out["ok__cool_tomorrow"] = (t1 < 20).astype(int)
    out["ok__low_solar"] = (sr < 10).astype(int) & (o3 < 150).astype(int)
    out["ok__windy_ventilation"] = (wind >= 25).astype(int)
    out["ok__high_latitude_autumn"] = ((lat >= 40) & (month >= 10) & (o3 < 100)).astype(int)
    out["ok__cooling_cloudy_humid"] = (((t0 - t1) >= 3) & (cc >= 70) & (hum >= 80) & (o3 < 150)).astype(int)
    out["ok__titration_high_no2_low_o3"] = ((no2 >= 40) & (o3 < 70)).astype(int)
    out["ok__borderline_o3_mild"] = ((o3 >= 85) & (o3 < 105) & (t1 < 26) & (wind > 16)).astype(int)

    return out
