import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    dtmax = df["temp_max_change_24h_c"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    cloud = df["cloud_cover_pct"]
    precip = df["precip_today_mm"]
    wind = df["wind_max_kmh"]
    hum = df["humidity_mean_pct"]
    rad = df["solar_radiation_mj_m2"]
    month = df["month"]
    wdir = df["wind_dir_deg"]

    # ---- cooler: evidence that tomorrow's max drops >= 2 C ----
    # Falling pressure at mid/high latitude: approaching trough / cold front
    out["cooler__falling_pressure_midlat"] = ((dp <= -2) & (lat >= 30)).astype(int)
    # Today warmed up notably (warm sector) - reversion likely
    out["cooler__warm_spike"] = ((dtmax >= 1.5) & (lat >= 20)).astype(int)
    # Hot day well above typical for mid/high latitude: pre-frontal heat
    out["cooler__hot_midlat"] = ((tmax >= 28) & (lat >= 35)).astype(int)
    # Rain with falling pressure: front passing
    out["cooler__rain_falling_pressure"] = ((precip >= 2) & (dp < -0.5) & (lat >= 25)).astype(int)
    # Autumn at high latitude: seasonal cooling trend
    out["cooler__autumn_highlat"] = ((month >= 10) & (lat >= 45)).astype(int)
    # Warm southerly flow (northern-hemisphere-style warm advection) with clouds
    out["cooler__warm_advection"] = (
        (wdir >= 135) & (wdir <= 250) & (dtmax > 0) & (lat >= 30) & (cloud >= 50)
    ).astype(int)
    # Strong winds with pressure falling: active frontal system
    out["cooler__windy_low"] = ((wind >= 18) & (dp < 0) & (lat >= 25)).astype(int)

    # ---- not: evidence against a >= 2 C drop ----
    # Tropics: very small day-to-day max temperature variability
    out["not__tropics"] = (lat < 25).astype(int)
    # Already cooled sharply today (front already passed)
    out["not__already_cooled"] = (dtmax <= -2).astype(int)
    # Rising pressure: post-frontal high building, stable
    out["not__rising_pressure"] = (dp >= 2).astype(int)
    # Clear, sunny day with stable/high pressure: settled weather
    out["not__clear_stable"] = ((cloud <= 30) & (dp >= -1)).astype(int)
    # Very small temperature change and steady pressure: persistence
    out["not__persistent"] = ((dtmax.abs() <= 1) & (dp.abs() <= 1)).astype(int)
    # Cold, overcast humid day: low max already, little room to drop
    out["not__cold_overcast"] = ((tmax <= 15) & (rad <= 8)).astype(int)
    # Humid tropical/monsoon regime with high dew point
    out["not__humid_monsoon"] = ((df["dew_point_c"] >= 22) & (hum >= 75)).astype(int)

    return out.fillna(0).astype(int)
