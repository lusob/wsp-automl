import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    month = df["month"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    precip = df["precip_today_mm"]
    phours = df["precip_hours_today"]
    hum = df["humidity_mean_pct"]
    dew = df["dew_point_c"]
    pres = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    solar = df["solar_radiation_mj_m2"]

    # ---- rain rules ----
    out["rain__rained_today_long"] = ((precip >= 2) & (phours >= 6) & (dp <= 3)).astype(int)
    out["rain__tropical_humid"] = ((lat < 25) & (dew >= 22) & (hum >= 72)).astype(int)
    out["rain__low_pressure"] = (pres <= 1008).astype(int)
    out["rain__falling_pressure_cloudy"] = ((dp <= -2) & (cloud >= 60) & (hum >= 70)).astype(int)
    out["rain__humid_overcast"] = ((hum >= 85) & (cloud >= 80) & (dp <= 1)).astype(int)
    out["rain__monsoon_season"] = ((lat < 25) & (month.isin([7, 8, 9, 10])) & (dew >= 20) & (precip > 0)).astype(int)
    out["rain__windy_falling_pressure"] = ((wind >= 25) & (dp < 0)).astype(int)

    # ---- dry rules ----
    out["dry__low_humidity"] = (hum < 50).astype(int)
    out["dry__low_dewpoint"] = (dew < 5).astype(int)
    out["dry__clear_sky"] = ((cloud <= 20) & (precip < 0.5)).astype(int)
    out["dry__high_pressure_rising"] = ((pres >= 1020) & (dp >= 0)).astype(int)
    out["dry__strong_pressure_rise"] = (dp >= 5).astype(int)
    out["dry__no_rain_today_midlat"] = ((precip == 0) & (lat >= 30) & (hum < 70)).astype(int)
    out["dry__hot_desert"] = ((tmax >= 35) & (hum < 45)).astype(int)
    out["dry__high_solar_dry"] = ((solar >= 22) & (precip == 0) & (cloud < 40)).astype(int)

    return out.fillna(0).astype(int)
