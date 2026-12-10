import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_tomorrow_c"]
    rad = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # Evidence for high ozone tomorrow
    out["high__ozone_today_very_high"] = (oz >= 140).astype(int)
    out["high__ozone_today_high_sunny"] = ((oz >= 100) & (rad >= 20)).astype(int)
    out["high__hot_tomorrow"] = (tt >= 32).astype(int)
    out["high__tropical_subtropical_warm"] = ((lat < 25) & (tt >= 24) & (oz >= 90)).astype(int)
    out["high__strong_sun_low_lat"] = ((rad >= 24) & (lat < 36) & (tt >= 25)).astype(int)
    out["high__hot_dry_clear"] = ((tt >= 30) & (hum <= 60) & (cc <= 50)).astype(int)
    out["high__stagnant_warm"] = ((wind <= 12) & (tt >= 27) & (oz >= 90)).astype(int)

    # Evidence for ok (no exceedance)
    out["ok__ozone_today_low"] = (oz < 80).astype(int)
    out["ok__cool_tomorrow"] = (tt < 20).astype(int)
    out["ok__low_radiation"] = (rad < 12).astype(int)
    out["ok__high_latitude"] = (lat >= 45).astype(int)
    out["ok__overcast_humid"] = ((cc >= 85) & (hum >= 75)).astype(int)
    out["ok__cooling_tomorrow"] = ((df["temp_max_today_c"] - tt) >= 4).astype(int)
    out["ok__windy"] = ((wind >= 20) & (oz < 120)).astype(int)
    out["ok__midlat_late_season"] = ((lat >= 30) & (month >= 10) & (oz < 100)).astype(int)

    return out
