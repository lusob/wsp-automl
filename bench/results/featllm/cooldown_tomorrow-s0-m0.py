import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    dp = df["pressure_change_24h_hpa"]
    dtmax = df["temp_max_change_24h_c"]
    precip = df["precip_today_mm"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    hum = df["humidity_mean_pct"]
    month = df["month"]
    wdir = df["wind_dir_deg"]

    # --- cooler: frontal passage / warm spike reversal signals ---
    out["cooler__falling_pressure_midlat"] = ((dp <= -4) & (lat >= 20)).astype(int)
    out["cooler__warm_spike_today"] = ((dtmax >= 3) & (lat >= 20)).astype(int)
    out["cooler__rain_and_clouds_midlat"] = ((precip >= 1) & (cloud >= 60) & (lat >= 20) & (dtmax >= -1)).astype(int)
    out["cooler__strong_wind_midlat"] = ((wind >= 17) & (lat >= 30) & (dtmax >= 0)).astype(int)
    out["cooler__autumn_highlat_moist"] = ((month >= 9) & (lat >= 45) & (hum >= 70) & (dp <= 1.5) & (dtmax >= 0)).astype(int)
    out["cooler__poleward_flow_shift"] = (((wdir >= 290) | (wdir <= 20)) & (lat >= 20) & (dp < 0) & (dtmax > 0)).astype(int)

    # --- not: stable / tropical / already-cooled conditions ---
    out["not__tropical"] = (lat < 15).astype(int)
    out["not__rising_pressure"] = (dp >= 1).astype(int)
    out["not__already_cooled_today"] = (dtmax <= -1).astype(int)
    out["not__clear_dry_stable"] = ((cloud <= 30) & (precip < 0.5) & (dp > -3)).astype(int)
    out["not__calm_winds"] = (wind < 11).astype(int)
    out["not__small_temp_change_steady_pressure"] = ((dtmax.abs() <= 1) & (dp.abs() <= 1.5)).astype(int)
    out["not__summer_month"] = ((month <= 8) & (dp > -4)).astype(int)

    return out
