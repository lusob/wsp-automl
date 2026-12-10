import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_today_c"]
    tm = df["temp_max_tomorrow_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # ---- high ----
    out["high__ozone_today_high"] = (oz > 100).astype(int)
    out["high__ozone_today_very_high"] = (oz > 125).astype(int)
    out["high__hot_sunny_tomorrow"] = ((tm >= 28) & (sr >= 20)).astype(int)
    out["high__warming_trend"] = ((tm - tt) >= 1.5).astype(int)
    out["high__stagnant_sunny"] = ((wind <= 13) & (sr >= 15) & (cc <= 60)).astype(int)
    out["high__near_threshold_warm"] = ((oz >= 85) & (tm >= 20) & (sr >= 15)).astype(int)
    out["high__dry_clear"] = ((hum <= 55) & (cc <= 20) & (tm >= 22)).astype(int)

    # ---- ok ----
    out["ok__ozone_today_low"] = (oz < 70).astype(int)
    out["ok__low_solar"] = (sr < 10).astype(int)
    out["ok__cold_tomorrow"] = (tm < 15).astype(int)
    out["ok__windy_tomorrow"] = (wind >= 20).astype(int)
    out["ok__high_lat_autumn"] = ((lat >= 50) & (month >= 9)).astype(int)
    out["ok__heavy_cloud_humid"] = ((cc >= 75) & (hum >= 80)).astype(int)
    out["ok__cooling_trend"] = ((tt - tm) >= 3).astype(int)
    out["ok__tropical_humid_clean"] = ((lat < 15) & (hum >= 80) & (no2 < 20)).astype(int)

    return out
