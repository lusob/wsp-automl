import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    dp = df["pressure_change_24h_hpa"]
    dT = df["temp_max_change_24h_c"]
    precip = df["precip_today_mm"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    hum = df["humidity_mean_pct"]
    month = df["month"]

    # Evidence for 'cooler'
    out["cooler__pressure_falling_midlat"] = ((dp <= -4) & (lat >= 20)).astype(int)
    out["cooler__big_warmup_today"] = ((dT >= 3) & (lat >= 20)).astype(int)
    out["cooler__warm_spike_falling_pressure"] = ((dT >= 1.5) & (dp <= -1)).astype(int)
    out["cooler__frontal_rain_wind"] = ((precip >= 5) & (wind >= 14) & (lat >= 20)).astype(int)
    out["cooler__windy_cloudy_midlat"] = ((wind >= 17) & (cloud >= 40) & (lat >= 25)).astype(int)
    out["cooler__autumn_highlat_mild"] = ((lat >= 45) & month.isin([9, 10, 11]) & (df["temp_max_c"] >= 12) & (hum >= 65)).astype(int)
    out["cooler__deep_low"] = ((df["pressure_msl_hpa"] <= 1009) & (lat >= 25)).astype(int)

    # Evidence for 'not'
    out["not__tropics"] = (lat < 20).astype(int)
    out["not__pressure_rising"] = (dp >= 1).astype(int)
    out["not__already_cooled"] = (dT <= -1).astype(int)
    out["not__dry_clear_high"] = ((cloud <= 30) & (precip <= 0.5) & (dp > -3)).astype(int)
    out["not__calm_weather"] = ((wind < 11) & (dp.abs() < 2)).astype(int)
    out["not__stable_temp"] = ((dT.abs() < 1) & (dp > -3)).astype(int)
    out["not__high_pressure"] = ((df["pressure_msl_hpa"] >= 1022) & (dp > -5)).astype(int)
    return out
