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

    # Evidence for high ozone tomorrow
    out["high__ozone_today_very_high"] = (oz >= 140).astype(int)
    out["high__ozone_today_above_100_warm"] = ((oz > 100) & (tm >= 24)).astype(int)
    out["high__polluted_warm_city"] = ((no2 >= 20) & (tm >= 25) & (oz >= 85)).astype(int)
    out["high__subtropical_hot"] = ((lat < 30) & (tm >= 28) & (oz >= 90)).astype(int)
    out["high__sunny_stagnant"] = ((sr >= 18) & (wind <= 15) & (oz >= 90)).astype(int)
    out["high__tropical_persistent"] = ((lat < 10) & (oz >= 105)).astype(int)
    out["high__warm_rising_temp_ozone_near"] = ((tm - tt >= 3) & (oz >= 85) & (tm >= 25)).astype(int)

    # Evidence for ok (no exceedance) tomorrow
    out["ok__ozone_today_low"] = (oz < 80).astype(int)
    out["ok__cool_tomorrow"] = (tm < 18).astype(int)
    out["ok__low_solar"] = (sr < 10).astype(int)
    out["ok__high_latitude"] = (lat >= 45).astype(int)
    out["ok__windy"] = (wind >= 25).astype(int)
    out["ok__late_season_midlat"] = ((month >= 10) & (lat >= 33) & (tm < 22)).astype(int)
    out["ok__cloudy_humid_cool"] = ((cc >= 85) & (hum >= 85) & (tm < 24)).astype(int)
    out["ok__clean_low_no2_moderate_ozone"] = ((no2 < 10) & (oz < 90) & (lat > 10)).astype(int)

    return out
