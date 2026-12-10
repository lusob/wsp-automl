import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    t_tom = df["temp_max_tomorrow_c"]
    t_today = df["temp_max_today_c"]
    lat = df["abs_latitude"]
    solar = df["solar_radiation_tomorrow_mj_m2"]
    cloud = df["cloud_cover_tomorrow_pct"]
    wind = df["wind_max_tomorrow_kmh"]
    hum = df["humidity_tomorrow_pct"]
    month = df["month"]

    # Evidence for 'high'
    out["high__ozone_today_very_high"] = (oz >= 140).astype(int)
    out["high__ozone_today_high_and_warm"] = ((oz >= 105) & (t_tom >= 22)).astype(int)
    out["high__lowlat_warm_moderate_ozone"] = ((lat < 30) & (t_tom >= 25) & (oz >= 90)).astype(int)
    out["high__polluted_warm_precursors"] = ((no2 >= 25) & (t_tom >= 22) & (oz >= 90)).astype(int)
    out["high__stagnant_with_ozone"] = ((wind <= 12) & (oz >= 100)).astype(int)
    out["high__hot_sunny_with_ozone"] = ((t_tom >= 28) & (solar >= 15) & (oz >= 90)).astype(int)
    out["high__warming_trend_polluted"] = (((t_tom - t_today) >= 4) & (no2 >= 20) & (oz >= 85)).astype(int)

    # Evidence for 'ok'
    out["ok__ozone_today_low"] = (oz < 80).astype(int)
    out["ok__high_latitude"] = (lat >= 45).astype(int)
    out["ok__cool_tomorrow"] = (t_tom < 18).astype(int)
    out["ok__weak_sun"] = (solar < 10).astype(int)
    out["ok__windy_tomorrow"] = (wind >= 25).astype(int)
    out["ok__very_dry_clean_air"] = ((hum < 35) & (oz < 100)).astype(int)
    out["ok__late_autumn_midlat"] = ((month >= 11) & (lat >= 30)).astype(int)
    out["ok__no2_titration_low_ozone"] = ((no2 >= 35) & (oz < 75)).astype(int)
    return out
