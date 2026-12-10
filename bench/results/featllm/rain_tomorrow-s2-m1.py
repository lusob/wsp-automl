import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    p = df["precip_today_mm"]
    ph = df["precip_hours_today"]
    rh = df["humidity_mean_pct"]
    dp = df["dew_point_c"]
    slp = df["pressure_msl_hpa"]
    dslp = df["pressure_change_24h_hpa"]
    cc = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    sol = df["solar_radiation_mj_m2"]

    # ---- rain evidence ----
    out["rain__persistent_rain_today"] = ((p >= 2) & (ph >= 6) & (dslp.abs() < 5)).astype(int)
    out["rain__tropical_humid"] = ((lat < 25) & (dp >= 20) & (rh >= 70)).astype(int)
    out["rain__falling_pressure_moist"] = ((dslp <= -1.5) & (rh >= 70)).astype(int)
    out["rain__low_pressure"] = ((slp < 1008) & (dslp < 3)).astype(int)
    out["rain__long_rain_hours"] = ((ph >= 9) & (dslp < 5)).astype(int)
    out["rain__overcast_humid_warm"] = ((cc >= 70) & (rh >= 80) & (tmin >= 20)).astype(int)
    out["rain__wet_tropics_season"] = ((lat < 10) & (p >= 1) & (rh >= 75)).astype(int)

    # ---- dry evidence ----
    out["dry__no_rain_low_humidity"] = ((p < 0.5) & (rh < 60)).astype(int)
    out["dry__very_dry_air"] = ((rh < 40) | (dp < 5)).astype(int)
    out["dry__clear_sky"] = ((cc < 25) & (p < 0.5)).astype(int)
    out["dry__high_pressure"] = ((slp >= 1022) & (dslp > -2) & (p < 1)).astype(int)
    out["dry__sharp_pressure_rise"] = (dslp >= 5).astype(int)
    out["dry__hot_desert"] = ((tmax >= 35) & (rh < 45)).astype(int)
    out["dry__no_rain_today"] = ((p == 0) & (ph == 0) & (cc < 60)).astype(int)
    out["dry__light_drizzle_cool"] = ((p < 1.5) & (ph <= 4) & (tmin < 15)).astype(int)

    return out.fillna(0).astype(int)
