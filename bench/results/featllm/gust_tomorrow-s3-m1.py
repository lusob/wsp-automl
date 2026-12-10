import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    gust = df["gusts_max_today_kmh"]
    wind = df["wind_max_kmh"]
    dp = df["dew_point_c"]
    pchg = df["pressure_change_24h_hpa"]
    pres = df["pressure_msl_hpa"]
    month = df["month"]

    # ---- windy evidence ----
    # Persistence: strong gusts today tend to continue tomorrow
    out["windy__high_gusts_today"] = (gust >= 38).astype(int)
    # Strong sustained wind today
    out["windy__strong_wind_max"] = (wind >= 17).astype(int)
    # Southern-hemisphere / westerly-belt mid-latitudes (Cape Town, Sydney, Buenos Aires)
    out["windy__midlat_westerly_belt"] = ((lat >= 33) & (lat <= 35)).astype(int)
    # Rapid pressure change signals passing fronts / tight gradients
    out["windy__big_pressure_change"] = (pchg.abs() >= 2.5).astype(int)
    # Strong high pressure ridge with tightening gradient, or deep low
    out["windy__pressure_extreme"] = ((pres >= 1025) | (pres <= 1005)).astype(int)
    # Cooler, drier air masses at higher latitudes in autumn/spring
    out["windy__cool_dry_airmass"] = ((dp <= 13) & (lat >= 30) & (gust >= 30)).astype(int)

    # ---- calm evidence ----
    # Deep tropics: weak pressure gradients
    out["calm__tropical_latitude"] = (lat < 15).astype(int)
    # Weak gusts today
    out["calm__low_gusts_today"] = (gust < 30).astype(int)
    # Light sustained wind
    out["calm__light_wind_max"] = (wind < 11).astype(int)
    # Very humid, warm air mass (tropical/monsoon, stable)
    out["calm__high_dew_point"] = (dp >= 20).astype(int)
    # Stable pressure, no frontal passage
    out["calm__stable_pressure"] = (pchg.abs() < 1.0).astype(int)
    # Hot day in low/sub-tropical latitude
    out["calm__hot_subtropics"] = ((df["temp_max_c"] >= 30) & (lat < 25)).astype(int)
    # Northern summer at mid-latitudes is typically less windy
    out["calm__nh_summer_midlat"] = (month.isin([7, 8]) & (lat >= 38) & (gust < 45)).astype(int)

    return out
