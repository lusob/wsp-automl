import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    wind_t = df["wind_max_tomorrow_kmh"]
    wind_d = df["wind_max_today_kmh"]
    precip_t = df["precip_tomorrow_mm"]
    hum_t = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    month = df["month"]

    # ---- evidence for 'high' ----
    out["high__pm25_today_above_guideline"] = (pm25 > 15).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 30).astype(int)
    out["high__pm25_near_threshold_calm"] = ((pm25 > 12) & (wind_t < 14)).astype(int)
    out["high__high_no2_traffic"] = ((no2 > 25) & (pm25 > 10)).astype(int)
    out["high__stagnant_both_days"] = ((wind_d < 13) & (wind_t < 13) & (pm25 > 10)).astype(int)
    out["high__fine_fraction_dominant"] = ((pm25 > 12) & (pm25 / pm10.replace(0, np.nan) > 0.8)).astype(int)
    out["high__autumn_heating_season"] = ((month >= 10) & (lat > 35) & (pm25 > 12)).astype(int)

    # ---- evidence for 'ok' ----
    out["ok__pm25_today_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 6).astype(int)
    out["ok__windy_tomorrow"] = ((wind_t > 18) & (pm25 < 40)).astype(int)
    out["ok__low_no2_clean_air"] = (no2 < 10).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 58) & (pm25 < 25)).astype(int)
    out["ok__coarse_dust_dominant"] = ((pm10 > 2 * pm25) & (pm25 < 15)).astype(int)
    out["ok__rain_washout_tomorrow"] = ((precip_t > 5) & (wind_t > 15) & (pm25 < 40)).astype(int)
    out["ok__dry_humid_stable_low"] = ((hum_t < 55) & (pm25 < 12)).astype(int)

    return out
