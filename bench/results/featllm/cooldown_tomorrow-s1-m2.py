import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    pchg = df["pressure_change_24h_hpa"]
    tchg = df["temp_max_change_24h_c"]
    wdir = df["wind_dir_deg"]

    # ---- cooler: signatures of an approaching/passing front in mid-latitudes ----
    out["cooler__falling_pressure_midlat"] = ((pchg <= -2.0) & (lat >= 30)).astype(int)
    out["cooler__warm_spike_today"] = (tchg >= 2.0).astype(int)
    out["cooler__hot_and_falling_pressure"] = ((df["temp_max_c"] >= 27) & (pchg < -1.5) & (lat >= 30)).astype(int)
    out["cooler__rain_with_low_pressure"] = ((df["precip_today_mm"] >= 3) & (df["pressure_msl_hpa"] <= 1011) & (lat >= 25)).astype(int)
    out["cooler__strong_wind_pressure_drop"] = ((df["wind_max_kmh"] >= 20) & (pchg < -1.0)).astype(int)
    out["cooler__low_mslp_midlat_summer"] = ((df["pressure_msl_hpa"] <= 1010) & (lat >= 30) & (df["month"] <= 9)).astype(int)
    out["cooler__westerly_or_nw_wind_drop"] = ((wdir >= 280) & (wdir <= 340) & (pchg < -1.0)).astype(int)

    # ---- not: stable, tropical, or already-cooled conditions ----
    out["not__tropical"] = (lat < 25).astype(int)
    out["not__rising_pressure"] = (pchg >= 1.0).astype(int)
    out["not__already_cooled_today"] = (tchg <= -1.0).astype(int)
    out["not__high_pressure"] = (df["pressure_msl_hpa"] >= 1019).astype(int)
    out["not__calm_winds"] = (df["wind_max_kmh"] < 12).astype(int)
    out["not__cold_day_little_room"] = (df["temp_max_c"] < 18).astype(int)
    out["not__steady_temps_steady_pressure"] = ((tchg.abs() < 1.0) & (pchg.abs() < 2.0)).astype(int)

    return out
