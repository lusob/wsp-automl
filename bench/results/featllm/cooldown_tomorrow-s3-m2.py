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
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    wdir = df["wind_dir_deg"]
    month = df["month"]
    dew = df["dew_point_c"]

    # ---- cooler: evidence that tomorrow's max will drop >= 2 C ----
    # Falling pressure in mid-latitudes: approaching front/trough
    out["cooler__falling_pressure_midlat"] = ((dp <= -2.5) & (lat >= 25)).astype(int)
    # Unusually warm day at mid/high latitudes (warm sector, likely to revert)
    out["cooler__warm_spike_highlat"] = ((tmax >= 28) & (lat >= 35) & (dtmax >= 0.5)).astype(int)
    # Day already warmed strongly: regression toward normal
    out["cooler__big_warmup"] = ((dtmax >= 3) & (lat >= 25) & (dp <= 0.5)).astype(int)
    # Autumn at high latitude: seasonal cooling plus frequent fronts
    out["cooler__autumn_highlat"] = ((month >= 10) & (lat >= 45)).astype(int)
    # Rain with moderate/strong wind in subtropics/mid-lat: frontal passage under way
    out["cooler__frontal_rain_wind"] = ((precip >= 10) & (wind >= 15) & (lat >= 23)).astype(int)
    # Autumn rain in subtropics (cold surge / front in late season)
    out["cooler__late_season_rain_subtrop"] = ((month >= 10) & (precip >= 5) & (lat >= 20) & (lat < 35)).astype(int)
    # Southerly/warm-advection wind on a hot day with falling pressure (pre-frontal)
    out["cooler__prefrontal_southerly"] = (
        (wdir >= 135) & (wdir <= 250) & (dp < 0) & (lat >= 30) & (tmax >= 25)
    ).astype(int)

    # ---- not: evidence that the max won't drop >= 2 C ----
    # Tropics: very stable day-to-day max temperatures
    out["not__tropics"] = (lat < 20).astype(int)
    # Rising pressure: post-frontal, cold air already arrived
    out["not__rising_pressure"] = (dp >= 2).astype(int)
    # Already cooled a lot today: the drop already happened
    out["not__already_cooled"] = (dtmax <= -2).astype(int)
    # Clear, dry high-pressure regime: persistence
    out["not__clear_high_pressure"] = ((cloud <= 25) & (p >= 1012) & (precip <= 0.5)).astype(int)
    # Cool day already (little room to drop much further in max)
    out["not__already_cool"] = (tmax <= 16).astype(int)
    # Steady pressure and stable temp (no change signal)
    out["not__steady"] = ((dp.abs() <= 1) & (dtmax.abs() <= 1) & (month <= 9)).astype(int)
    # Humid monsoon regime (warm, very moist, low latitude)
    out["not__monsoon_humid"] = ((dew >= 22) & (hum >= 75) & (lat < 30)).astype(int)
    return out
