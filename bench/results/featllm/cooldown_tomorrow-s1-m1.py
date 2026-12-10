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
    p = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    wdir = df["wind_dir_deg"]
    dtmax = df["temp_max_change_24h_c"]

    # ---- cooler: evidence a front / cool-down is coming ----
    # Falling pressure ahead of a front in the mid-latitudes
    out["cooler__falling_pressure_midlat"] = ((dp <= -2) & (lat >= 25) & (lat <= 60)).astype(int)
    # Today warmed up sharply (pre-frontal warmth, likely to revert)
    out["cooler__big_warmup_today"] = (dtmax >= 2).astype(int)
    # Hot summer day in the mid-latitudes with rain/convection
    out["cooler__hot_with_rain"] = ((tmax >= 28) & (precip >= 2) & (lat >= 25)).astype(int)
    # Strong winds plus falling pressure (frontal passage)
    out["cooler__windy_falling"] = ((wind >= 20) & (dp < 0)).astype(int)
    # Large diurnal range with very warm max (dry, warm advection; likely to revert)
    out["cooler__large_range_warm"] = (((tmax - tmin) >= 12) & (tmax >= 25) & (lat >= 25)).astype(int)
    # Low pressure in the mid-latitudes during warm season
    out["cooler__low_pressure_summer"] = ((p <= 1010) & (lat >= 25) & month.isin([7, 8, 9])).astype(int)
    # Warm moist sector: high dew point with falling pressure outside the tropics
    out["cooler__warm_sector"] = ((dew >= 17) & (dp < -1.5) & (lat >= 25)).astype(int)

    # ---- not: evidence for a stable or continuing pattern ----
    # Tropics: little day-to-day variation in max temperature
    out["not__tropics"] = (lat < 25).astype(int)
    # Rising or steady pressure (high building in, post-frontal)
    out["not__rising_pressure"] = (dp >= 0).astype(int)
    # Today already cooled (front already passed)
    out["not__already_cooled"] = (dtmax <= -1).astype(int)
    # High pressure, stable regime
    out["not__high_pressure"] = (p >= 1018).astype(int)
    # Cool day already: limited room to drop
    out["not__cool_day"] = (tmax < 20).astype(int)
    # Light winds: no strong advection
    out["not__light_wind"] = (wind < 14).astype(int)
    # Overcast, cool, humid: already in a cool airmass
    out["not__overcast_humid"] = ((cloud >= 80) & (hum >= 80)).astype(int)

    return out
