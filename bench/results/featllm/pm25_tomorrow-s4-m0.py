import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pm25 = df["pm25_today"]
    pm10 = df["pm10_today"]
    no2 = df["no2_today"]
    ozone = df["ozone_today"]
    wind_t = df["wind_max_today_kmh"]
    wind_tm = df["wind_max_tomorrow_kmh"]
    precip_tm = df["precip_tomorrow_mm"]
    hum_tm = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]

    # --- evidence for 'high' ---
    out["high__pm25_today_above_guideline"] = (pm25 > 15).astype(int)
    out["high__pm25_today_very_high"] = (pm25 > 30).astype(int)
    out["high__high_no2_traffic"] = (no2 > 30).astype(int)
    out["high__stagnant_tomorrow"] = ((wind_tm < 12) & (pm25 > 10)).astype(int)
    out["high__low_wind_both_days"] = ((wind_t < 12) & (wind_tm < 12)).astype(int)
    out["high__pm25_dominates_pm10"] = ((pm25 / pm10.replace(0, np.nan) > 0.8) & (pm25 > 12)).astype(int)
    out["high__polluted_latitude_band"] = ((lat > 15) & (lat < 45) & (pm25 > 12)).astype(int)
    out["high__tropical_humid_buildup"] = ((lat < 10) & (pm25 > 13) & (wind_tm < 12)).astype(int)

    # --- evidence for 'ok' ---
    out["ok__pm25_today_low"] = (pm25 < 10).astype(int)
    out["ok__pm25_today_very_low"] = (pm25 < 5).astype(int)
    out["ok__low_no2_clean_air"] = (no2 < 10).astype(int)
    out["ok__windy_tomorrow"] = (wind_tm >= 18).astype(int)
    out["ok__high_latitude"] = (lat > 58).astype(int)
    out["ok__rain_washout_tomorrow"] = ((precip_tm >= 5) & (pm25 < 20)).astype(int)
    out["ok__coarse_dust_dominated"] = ((pm25 / pm10.replace(0, np.nan) < 0.5)).astype(int)
    out["ok__dry_breezy_moderate_pm"] = ((hum_tm < 55) & (pm25 < 15)).astype(int)

    return out
