import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    o3 = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    t0 = df["temp_max_today_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # Evidence for 'high'
    out["high__persistence_high_ozone"] = (o3 >= 105).astype(int)
    out["high__very_high_ozone_today"] = (o3 >= 140).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tt >= 28) & (sr >= 20)).astype(int)
    out["high__clear_strong_sun"] = ((cc <= 40) & (sr >= 17)).astype(int)
    out["high__stagnant_warm"] = ((wind <= 12) & (tt >= 22) & (o3 >= 90)).astype(int)
    out["high__warming_trend_with_ozone"] = ((tt - t0 >= 1.5) & (o3 >= 90)).astype(int)
    out["high__dry_sunny"] = ((hum <= 60) & (sr >= 15) & (tt >= 20)).astype(int)

    # Evidence for 'ok'
    out["ok__low_ozone_today"] = (o3 < 80).astype(int)
    out["ok__cold_tomorrow"] = (tt < 15).astype(int)
    out["ok__weak_sun"] = (sr < 10).astype(int)
    out["ok__high_latitude_cool_season"] = ((lat >= 50) & ((month >= 9) | (tt < 20))).astype(int)
    out["ok__windy"] = (wind >= 20).astype(int)
    out["ok__humid_cloudy"] = ((hum >= 82) & (cc >= 60)).astype(int)
    out["ok__cooling_trend"] = ((t0 - tt >= 3)).astype(int)
    out["ok__tropical_humid_low_o3"] = ((lat < 15) & (hum >= 80) & (o3 < 100)).astype(int)

    return out
