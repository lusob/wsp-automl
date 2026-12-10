import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    month = df["month"]
    tmax = df["temp_max_c"]
    dtmax = df["temp_max_change_24h_c"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    precip = df["precip_today_mm"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    wdir = df["wind_dir_deg"]
    tmin = df["temp_min_c"]

    # ---- cooler: evidence a front / cooling is coming ----
    # falling pressure ahead of a front in mid/high latitudes
    out["cooler__pressure_falling_midlat"] = ((dp <= -4) & (lat >= 23)).astype(int)
    # today warmed notably (warm sector), likely to drop back
    out["cooler__warm_spike"] = ((dtmax >= 2.5) & (lat >= 20)).astype(int)
    # low pressure system overhead in midlatitudes
    out["cooler__low_pressure"] = ((p <= 1012) & (lat >= 30)).astype(int)
    # autumn in higher latitudes: seasonal cooling trend
    out["cooler__autumn_highlat"] = ((month >= 9) & (lat >= 45) & (dp < 1)).astype(int)
    # windy rainy day (frontal passage) outside tropics
    out["cooler__windy_wet"] = ((wind >= 17) & (precip >= 1) & (lat >= 23)).astype(int)
    # warm, humid, cloudy midlatitude day with falling pressure
    out["cooler__cloudy_falling"] = ((cloud >= 60) & (dp < -2) & (lat >= 20)).astype(int)
    # warm-advection southerly/northerly winds (equatorward-sourced) with warm spike
    out["cooler__warm_advection"] = ((dtmax >= 1.5) & (dp < 0) & (lat >= 30) & (month >= 9)).astype(int)

    # ---- not: evidence of stable / persistent weather ----
    # tropical regime: little day-to-day variability
    out["not__tropics"] = (lat < 15).astype(int)
    # rising pressure: high building, front already passed
    out["not__pressure_rising"] = (dp >= 1).astype(int)
    # already cooled today (front passed)
    out["not__already_cooled"] = (dtmax <= -1).astype(int)
    # clear, dry, sunny conditions (stable anticyclone)
    out["not__clear_dry"] = ((cloud <= 30) & (precip < 0.5)).astype(int)
    # high pressure
    out["not__high_pressure"] = (p >= 1020).astype(int)
    # summer midlatitude heat: stable
    out["not__summer"] = (month <= 8).astype(int)
    # small change today and steady pressure
    out["not__steady"] = ((dtmax.abs() <= 1) & (dp.abs() <= 2)).astype(int)
    # very humid warm nights (maritime/tropical airmass)
    out["not__warm_humid_airmass"] = ((tmin >= 20) & (hum >= 65)).astype(int)

    return out
