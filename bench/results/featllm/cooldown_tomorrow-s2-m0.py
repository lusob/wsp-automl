import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    dtmax = df["temp_max_change_24h_c"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    precip = df["precip_today_mm"]
    cloud = df["cloud_cover_pct"]
    hum = df["humidity_mean_pct"]
    wind = df["wind_max_kmh"]
    month = df["month"]
    dew = df["dew_point_c"]
    spread = tmax - df["temp_min_c"]

    # ---- cooler: evidence tomorrow's max drops >= 2 C ----
    # Warmed up today -> regression / pre-frontal warm day
    out["cooler__warmed_today"] = (dtmax >= 1.5).astype(int)
    # Falling pressure ahead of a front in mid/high latitudes
    out["cooler__falling_pressure_midlat"] = ((dp <= -2) & (lat >= 30)).astype(int)
    # Warm pre-frontal day with falling pressure
    out["cooler__warm_and_falling"] = ((dtmax >= 1) & (dp < 0)).astype(int)
    # Autumn mid/high latitudes: seasonal cooling + more frequent fronts
    out["cooler__autumn_midhigh_lat"] = ((month >= 9) & (lat >= 40) & (dtmax > 0)).astype(int)
    # Low pressure system nearby
    out["cooler__low_pressure"] = ((p <= 1005) & (lat >= 30)).astype(int)
    # Clear, dry warm day (large diurnal range) that has just warmed - likely to revert
    out["cooler__clear_warm_spike"] = ((cloud <= 40) & (dtmax >= 2) & (spread >= 9)).astype(int)
    # Strong wind with falling pressure (frontal passage)
    out["cooler__windy_falling"] = ((wind >= 20) & (dp < -1)).astype(int)

    # ---- not: evidence tomorrow is not >= 2 C cooler ----
    # Tropics: very stable day-to-day max temps
    out["not__tropics"] = (lat < 25).astype(int)
    # Already cooled sharply today (front already passed)
    out["not__already_cooled"] = (dtmax <= -2).astype(int)
    # Rising pressure / post-frontal high building
    out["not__rising_pressure"] = ((dp >= 3) & (dtmax <= 1)).astype(int)
    # Wet, overcast day -> max already suppressed
    out["not__wet_overcast"] = ((precip >= 2) & (cloud >= 80)).astype(int)
    # Humid tropical/monsoon air mass
    out["not__humid_warm_airmass"] = ((dew >= 18) & (hum >= 60) & (dtmax < 1.5)).astype(int)
    # Steady weather: little change in temp and pressure
    out["not__steady"] = ((dtmax.abs() < 1) & (dp.abs() < 1.5)).astype(int)
    # High, stable pressure
    out["not__high_pressure_stable"] = ((p >= 1020) & (dp > -2)).astype(int)
    return out
