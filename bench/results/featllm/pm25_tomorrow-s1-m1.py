import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    wind_t = df["wind_max_tomorrow_kmh"]
    wind_d = df["wind_max_today_kmh"]
    prec_t = df["precip_tomorrow_mm"]
    prec_d = df["precip_today_mm"]
    hum_t = df["humidity_tomorrow_pct"]
    temp_t = df["temp_max_tomorrow_c"]
    lat = df["abs_latitude"]
    month = df["month"]

    # Evidence for "high"
    out["high__pm25_today_above_17"] = (pm25 > 17).astype(int)
    out["high__pm25_very_high"] = (pm25 > 30).astype(int)
    out["high__pm10_high"] = (pm10 > 40).astype(int)
    out["high__no2_high_traffic"] = (no2 > 25).astype(int)
    out["high__stagnant_tomorrow"] = ((wind_t < 11) & (pm25 > 12)).astype(int)
    out["high__dry_calm_moderate_pm"] = (
        (prec_t < 1) & (wind_t < 16) & (pm25 > 14.5)
    ).astype(int)
    out["high__autumn_low_lat_polluted"] = (
        (month >= 10) & (lat < 40) & (pm25 > 14)
    ).astype(int)
    out["high__wind_dropping"] = (
        (wind_t < wind_d - 5) & (pm25 > 12)
    ).astype(int)

    # Evidence for "ok"
    out["ok__pm25_today_low"] = (pm25 < 12).astype(int)
    out["ok__pm25_very_low"] = (pm25 < 7).astype(int)
    out["ok__windy_tomorrow"] = (wind_t > 18).astype(int)
    out["ok__rain_washout_tomorrow"] = ((prec_t > 5) & (pm25 < 17)).astype(int)
    out["ok__rainy_today_and_tomorrow"] = ((prec_d > 2) & (prec_t > 2) & (pm25 < 16)).astype(int)
    out["ok__high_latitude_clean"] = ((lat > 45) & (pm25 < 15) & (no2 < 25)).astype(int)
    out["ok__low_no2_low_pm10"] = ((no2 < 12) & (pm10 < 30) & (pm25 < 15)).astype(int)
    out["ok__cool_humid_ventilated"] = ((temp_t < 20) & (wind_t > 15) & (pm25 < 15)).astype(int)

    return out
