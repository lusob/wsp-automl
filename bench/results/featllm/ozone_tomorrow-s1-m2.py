import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    t0 = df["temp_max_today_c"]
    rad = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # --- high ozone evidence ---
    out["high__ozone_persist_high"] = (oz >= 110).astype(int)
    out["high__hot_tomorrow"] = (tt >= 30).astype(int)
    out["high__sunny_strong_rad"] = ((rad >= 18) & (cc <= 50)).astype(int)
    out["high__ozone_near_and_warm"] = ((oz >= 90) & (tt >= 25)).astype(int)
    out["high__stagnant_polluted"] = ((wind <= 12) & (no2 >= 20) & (oz >= 80)).astype(int)
    out["high__dry_warm"] = ((hum <= 55) & (tt >= 24)).astype(int)
    out["high__warming_trend_sunny"] = ((tt - t0 >= 2) & (rad >= 20)).astype(int)

    # --- ok evidence ---
    out["ok__low_ozone_today"] = (oz <= 70).astype(int)
    out["ok__cool_tomorrow"] = (tt <= 20).astype(int)
    out["ok__weak_radiation"] = (rad <= 11).astype(int)
    out["ok__cloudy_humid"] = ((cc >= 80) & (hum >= 80)).astype(int)
    out["ok__windy_ventilated"] = (wind >= 20).astype(int)
    out["ok__cooling_trend"] = ((t0 - tt) >= 3).astype(int)
    out["ok__high_lat_autumn"] = ((lat >= 45) & (df["month"] >= 9)).astype(int)
    out["ok__no2_titration_low_ozone"] = ((no2 >= 40) & (oz <= 100)).astype(int)

    return out
