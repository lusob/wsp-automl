import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    pchg = df["pressure_change_24h_hpa"]
    tchg = df["temp_max_change_24h_c"]
    wdir = df["wind_dir_deg"]
    hum = df["humidity_mean_pct"]
    tmax = df["temp_max_c"]
    dew = df["dew_point_c"]
    precip = df["precip_today_mm"]
    wind = df["wind_max_kmh"]
    pres = df["pressure_msl_hpa"]
    cloud = df["cloud_cover_pct"]

    midlat = (lat >= 30) & (lat <= 60)
    tropics = lat < 25

    # --- cooler: pre-frontal / warm-sector signatures in mid-latitudes ---
    out["cooler__falling_pressure_midlat"] = (midlat & (pchg <= -2)).astype(int)
    out["cooler__warmed_today_midlat"] = (midlat & (tchg >= 1.5)).astype(int)
    out["cooler__low_pressure_midlat"] = (midlat & (pres <= 1010)).astype(int)
    out["cooler__warm_sector_southerly"] = (
        midlat & (((wdir >= 150) & (wdir <= 260)) | (pchg < -2)) & (tmax >= 25) & (dew >= 15)
    ).astype(int)
    out["cooler__hot_humid_with_rain"] = (
        midlat & (tmax >= 27) & (precip >= 2) & (dew >= 16)
    ).astype(int)
    out["cooler__windy_falling_pressure"] = (
        (lat >= 25) & (wind >= 20) & (pchg < -1)
    ).astype(int)
    out["cooler__big_warm_spike"] = (tchg >= 4).astype(int)

    # --- not: stable / tropical / already-cooled signatures ---
    out["not__tropics"] = tropics.astype(int)
    out["not__rising_pressure"] = (pchg >= 1).astype(int)
    out["not__already_cooled_today"] = (tchg <= -1).astype(int)
    out["not__high_pressure"] = (pres >= 1018).astype(int)
    out["not__cool_day"] = (tmax < 20).astype(int)
    out["not__clear_calm"] = ((cloud <= 20) & (wind < 15) & (pchg > -2)).astype(int)
    out["not__steady_pressure_temp"] = (
        (pchg.abs() < 1) & (tchg.abs() < 1)
    ).astype(int)
    out["not__autumn_saturated"] = ((df["month"] >= 10) & (hum >= 85)).astype(int)

    return out
