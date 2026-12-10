import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    o3 = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_today_c"]
    tm = df["temp_max_tomorrow_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # --- high ozone evidence ---
    out["high__persistence_very_high_today"] = (o3 >= 140).astype(int)
    out["high__persistence_above_110"] = (o3 > 110).astype(int)
    out["high__hot_tomorrow"] = (tm >= 30).astype(int)
    out["high__sunny_strong_radiation"] = ((sr >= 18) & (cc <= 60)).astype(int)
    out["high__stagnant_warm"] = ((wind <= 14) & (tm >= 24)).astype(int)
    out["high__dry_hot"] = ((hum <= 55) & (tm >= 25)).astype(int)
    out["high__moderate_o3_and_sunny"] = ((o3 >= 90) & (sr >= 15) & (tm >= 24)).astype(int)
    out["high__warming_trend_strong_sun"] = ((tm - tt >= 2) & (sr >= 20)).astype(int)

    # --- ok (not exceeding) evidence ---
    out["ok__low_ozone_today"] = (o3 < 70).astype(int)
    out["ok__cool_tomorrow"] = (tm < 18).astype(int)
    out["ok__weak_radiation"] = (sr < 11).astype(int)
    out["ok__windy"] = (wind >= 20).astype(int)
    out["ok__humid_overcast"] = ((hum >= 80) & (cc >= 75)).astype(int)
    out["ok__cooling_trend"] = ((tt - tm) >= 3).astype(int)
    out["ok__high_lat_autumn"] = ((lat >= 45) & (df["month"] >= 9)).astype(int)
    out["ok__no2_titration_cloudy"] = ((no2 >= 40) & (cc >= 60)).astype(int)

    return out
