import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    month = df["month"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    precip = df["precip_today_mm"]
    hum = df["humidity_mean_pct"]
    dew = df["dew_point_c"]
    pres = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    wdir = df["wind_dir_deg"]
    solar = df["solar_radiation_mj_m2"]
    dtmax = df["temp_max_change_24h_c"]

    midlat = lat >= 30
    autumn = month.isin([9, 10, 11])

    # ---- cooler: evidence tomorrow's max drops >= 2 C ----
    # Warm-up today in mid-latitudes -> often reverses (pre-frontal warmth)
    out["cooler__midlat_warmed_today"] = (midlat & (dtmax >= 1.5)).astype(int)
    # Falling pressure in mid-latitudes -> approaching front/trough
    out["cooler__midlat_pressure_falling"] = (midlat & (dp <= -1.5)).astype(int)
    # Pre-frontal warm sector: warm-up with falling pressure
    out["cooler__warm_sector_falling_p"] = ((dtmax >= 1.0) & (dp < -1.0) & midlat).astype(int)
    # Extreme heat today: likely regression to the mean
    out["cooler__extreme_heat"] = (tmax >= 40).astype(int)
    # Autumn mid/high latitude with warming: seasonal cooling plus front risk
    out["cooler__autumn_midlat_warming"] = (autumn & (lat >= 35) & (dtmax > 0.5)).astype(int)
    # Southerly/southwesterly (warm advection) winds in mid-latitudes with low pressure
    out["cooler__warm_advection_lowp"] = (
        midlat & wdir.between(150, 260) & (pres < 1010)
    ).astype(int)
    # Windy day in mid-latitudes with falling pressure (frontal passage)
    out["cooler__windy_falling_p"] = (midlat & (wind >= 20) & (dp < 0)).astype(int)

    # ---- not: evidence of persistence / no large drop ----
    # Tropics: very stable daily max temperatures
    out["not__tropics"] = (lat < 25).astype(int)
    # Max already dropped today: the cold air has arrived
    out["not__already_cooled"] = (dtmax <= -1.5).astype(int)
    # Rising pressure: post-frontal high building in
    out["not__pressure_rising"] = (dp >= 1.0).astype(int)
    # Clear, dry, stable desert/subtropical regime
    out["not__clear_dry_stable"] = ((cloud <= 15) & (precip.fillna(0) < 0.5) & (dp > -1.0)).astype(int)
    # Already cool and cloudy/rainy day: max suppressed, little room to drop
    out["not__suppressed_max"] = ((cloud >= 80) & (precip >= 5) & (dtmax <= 2)).astype(int)
    # Small day-to-day change and steady pressure: persistent regime
    out["not__steady_regime"] = ((dtmax.abs() <= 1.0) & (dp.abs() <= 1.0)).astype(int)
    # High pressure (anticyclone) without recent warming
    out["not__high_pressure_no_warmup"] = ((pres >= 1020) & (dtmax <= 1.0) & (dp > -1.5)).astype(int)
    # Humid, warm night (maritime/tropical air mass) - small diurnal swings
    out["not__humid_warm_airmass"] = ((dew >= 20) & ((tmax - tmin) <= 10)).astype(int)

    return out
