import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    o3 = df["ozone_today"]
    wt = df["wind_max_today_kmh"]
    wn = df["wind_max_tomorrow_kmh"]
    pt = df["precip_today_mm"]
    pn = df["precip_tomorrow_mm"]
    temp = df["temp_max_tomorrow_c"]
    hum = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # ---- high ----
    out["high__pm25_today_above_15"] = (pm25 > 15).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 25).astype(int)
    out["high__no2_traffic_pollution"] = (no2 > 17).astype(int)
    out["high__calm_tomorrow_moderate_pm"] = ((wn < 12) & (pm25 > 11)).astype(int)
    out["high__low_wind_both_days"] = ((wt < 13) & (wn < 15) & (pm25 > 10)).astype(int)
    out["high__humid_tropics_elevated_pm"] = ((lat < 25) & (hum >= 75) & (pm25 > 13)).astype(int)
    out["high__hot_dry_city_pm"] = ((temp > 33) & (pm25 > 13) & (no2 > 15)).astype(int)
    out["high__pm25_dominant_fraction"] = ((pm25 / pm10.replace(0, np.nan) > 0.75) & (pm25 > 12)).astype(int)

    # ---- ok ----
    out["ok__pm25_today_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__windy_tomorrow"] = ((wn >= 20) & (pm25 < 17)).astype(int)
    out["ok__rain_washout_tomorrow"] = ((pn >= 5) & (pm25 < 17)).astype(int)
    out["ok__low_no2_clean_air"] = (no2 < 8).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 12)).astype(int)
    out["ok__coarse_dust_dominant"] = ((pm25 / pm10.replace(0, np.nan) < 0.45) & (pm25 < 15)).astype(int)
    out["ok__mild_temp_low_pm"] = ((temp < 22) & (pm25 < 12)).astype(int)

    return out
