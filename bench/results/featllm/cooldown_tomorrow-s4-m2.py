import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    dtmax = df["temp_max_change_24h_c"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    rh = df["humidity_mean_pct"]
    cc = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    precip = df["precip_today_mm"]
    month = df["month"]
    dew = df["dew_point_c"]
    tmin = df["temp_min_c"]

    # --- cooler: evidence that tomorrow's max drops >= 2 C ---
    # Big warm-up today tends to revert (warm sector before a front)
    out["cooler__big_warmup_today"] = (dtmax >= 2.0).astype(int)
    # Falling pressure at mid/high latitude: approaching low/front
    out["cooler__falling_pressure_midlat"] = ((dp <= -1.5) & (lat >= 30)).astype(int)
    # Autumn at mid/high latitude: seasonal cooling + frontal activity
    out["cooler__autumn_midlat"] = ((month >= 10) & (lat >= 35)).astype(int)
    # Very hot extreme day: likely to regress toward normal
    out["cooler__extreme_heat"] = (tmax >= 40).astype(int)
    # Dry air with large diurnal range at mid-latitude after warm-up (pre-frontal)
    out["cooler__dry_large_range_warm"] = (((tmax - tmin) >= 11) & (dew <= 5) & (dtmax > 0)).astype(int)
    # Low pressure with strong wind at mid/high latitude (frontal passage)
    out["cooler__low_pressure_windy"] = ((p <= 1006) & (wind >= 18) & (lat >= 35)).astype(int)

    # --- not: evidence that tomorrow will NOT be >= 2 C cooler ---
    # Tropics: very stable day-to-day maxima
    out["not__tropical"] = (lat < 23.5).astype(int)
    # Already cooled today: further big drop less likely
    out["not__already_cooled"] = (dtmax <= -1.5).astype(int)
    # Rising pressure: high building, stable
    out["not__rising_pressure"] = (dp >= 1.0).astype(int)
    # Humid, cloudy, moist air mass: small temperature swings
    out["not__humid_cloudy"] = ((rh >= 80) & (cc >= 60)).astype(int)
    # Steady temps with little pressure change
    out["not__steady"] = ((dtmax.abs() < 1.0) & (dp.abs() < 1.0)).astype(int)
    # Summer subtropical clear desert regime (persistent)
    out["not__summer_subtropical_clear"] = ((lat < 35) & (month <= 9) & (cc <= 20) & (tmax < 40)).astype(int)
    # Very high moisture (tropical/monsoon) air
    out["not__high_dewpoint"] = (dew >= 20).astype(int)

    return out
