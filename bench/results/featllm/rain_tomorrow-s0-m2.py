import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    lat = df["abs_latitude"]
    month = df["month"]
    precip = df["precip_today_mm"]
    phours = df["precip_hours_today"]
    hum = df["humidity_mean_pct"]
    dew = df["dew_point_c"]
    pres = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    cloud = df["cloud_cover_pct"]
    solar = df["solar_radiation_mj_m2"]
    tmax = df["temp_max_c"]

    # ---- rain evidence ----
    out["rain__persistent_rain_hours"] = (phours >= 8).astype(int)
    out["rain__humid_and_overcast"] = ((hum >= 80) & (cloud >= 75)).astype(int)
    out["rain__falling_pressure"] = (dp <= -2).astype(int)
    out["rain__low_pressure"] = (pres <= 1008).astype(int)
    out["rain__tropical_moist"] = ((lat <= 25) & (dew >= 20)).astype(int)
    out["rain__tropical_wet_day"] = ((lat <= 25) & (precip >= 1)).astype(int)
    out["rain__high_lat_autumn_wet"] = ((lat >= 50) & (month >= 9) & (hum >= 85) & (cloud >= 80)).astype(int)

    # ---- dry evidence ----
    out["dry__low_humidity"] = (hum <= 45).astype(int)
    out["dry__no_rain_today"] = ((precip < 0.2) & (phours <= 1)).astype(int)
    out["dry__high_pressure"] = (pres >= 1022).astype(int)
    out["dry__rising_pressure"] = (dp >= 3).astype(int)
    out["dry__clear_sky"] = (cloud <= 35).astype(int)
    out["dry__dry_air"] = (dew <= 8).astype(int)
    out["dry__sunny_hot_subtropics"] = ((lat > 25) & (lat < 45) & (solar >= 25) & (tmax >= 28)).astype(int)

    return out
