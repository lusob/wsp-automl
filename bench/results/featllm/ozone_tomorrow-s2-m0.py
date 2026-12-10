import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    sol = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # high rules
    out["high__ozone_today_very_high"] = (oz >= 140).astype(int)
    out["high__ozone_today_high_sunny"] = ((oz >= 100) & (sol >= 20)).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tt >= 30) & (sol >= 20) & (cc <= 50)).astype(int)
    out["high__low_lat_strong_sun"] = ((lat <= 25) & (sol >= 20)).astype(int)
    out["high__polluted_precursors_sun"] = ((no2 >= 20) & (sol >= 18) & (tt >= 24)).astype(int)
    out["high__stagnant_warm"] = ((wind <= 13) & (tt >= 25) & (oz >= 90)).astype(int)
    out["high__dry_hot"] = ((hum <= 60) & (tt >= 27)).astype(int)

    # ok rules
    out["ok__ozone_today_low"] = (oz < 80).astype(int)
    out["ok__low_solar"] = (sol < 12).astype(int)
    out["ok__cool_tomorrow"] = (tt < 20).astype(int)
    out["ok__high_latitude"] = (lat >= 45).astype(int)
    out["ok__very_cloudy_humid"] = ((cc >= 85) & (hum >= 75)).astype(int)
    out["ok__windy_clean"] = ((wind >= 18) & (oz < 100)).astype(int)
    out["ok__moderate_ozone_low_sun"] = ((oz < 110) & (sol < 18)).astype(int)
    return out
