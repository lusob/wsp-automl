import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    dtmax = df["temp_max_change_24h_c"]
    dp = df["pressure_change_24h_hpa"]
    rain = df["precip_today_mm"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    month = df["month"]
    p = df["pressure_msl_hpa"]
    wdir = df["wind_dir_deg"]
    dew = df["dew_point_c"]

    # --- cooler ---
    # Big warm-up today in mid-latitudes: warm spike before a front, likely to revert
    out["cooler__big_warmup_midlat"] = ((dtmax >= 2) & (lat >= 30)).astype(int)
    # Falling pressure + rain + wind in mid/high latitudes: frontal passage
    out["cooler__falling_pressure_front"] = ((dp <= -1.5) & (lat >= 35) & ((rain >= 1) | (wind >= 18))).astype(int)
    # Extreme heat day: very hot max with low humidity, likely to fall back
    out["cooler__extreme_heat"] = ((tmax >= 40) & (hum <= 35)).astype(int)
    # Autumn high latitudes: seasonal cooling trend, especially after warm day
    out["cooler__autumn_highlat_warm"] = ((month >= 10) & (lat >= 38) & (dtmax >= 1)).astype(int)
    # Hot max much higher than dew point in midlatitudes with falling pressure (pre-frontal)
    out["cooler__prefrontal_dry_hot"] = ((lat >= 30) & (dp < -1) & ((tmax - dew) >= 15)).astype(int)
    # Warm day with southerly/westerly winds ahead of a front at higher latitudes
    out["cooler__warm_advection_highlat"] = ((lat >= 45) & (dtmax >= 1.5) & (wdir >= 150) & (wdir <= 260)).astype(int)

    # --- not ---
    # Tropics: very stable day-to-day maxima
    out["not__tropics"] = (lat < 25).astype(int)
    # Already cooled today: further big drop less likely
    out["not__already_cooled"] = (dtmax <= -1.5).astype(int)
    # Rising pressure (post-frontal, high building): stable/recovering
    out["not__rising_pressure"] = (dp >= 1.5).astype(int)
    # Small change today and steady pressure: persistence
    out["not__steady_regime"] = ((dtmax.abs() <= 1) & (dp.abs() <= 1)).astype(int)
    # Clear, dry, sunny subtropical desert regime
    out["not__desert_clear"] = ((cloud <= 15) & (hum <= 55) & (lat >= 25) & (lat <= 35) & (tmax < 40)).astype(int)
    # Heavy cloud/rain day already suppressed max: little room to drop further
    out["not__cloudy_suppressed"] = ((cloud >= 80) & (dtmax <= 0.5)).astype(int)
    # High pressure ridge with no warm spike
    out["not__high_pressure_no_spike"] = ((p >= 1020) & (dtmax < 1)).astype(int)

    return out
