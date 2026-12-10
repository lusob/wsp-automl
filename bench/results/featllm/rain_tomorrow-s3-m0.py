import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    precip = df["precip_today_mm"]
    phours = df["precip_hours_today"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    dpc = df["pressure_change_24h_hpa"]
    pres = df["pressure_msl_hpa"]
    dew = df["dew_point_c"]
    lat = df["abs_latitude"]
    solar = df["solar_radiation_mj_m2"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]

    # ---- rain evidence ----
    out["rain__heavy_precip_today"] = (precip >= 10).astype(int)
    out["rain__long_rain_hours"] = (phours >= 12).astype(int)
    out["rain__very_humid_overcast"] = ((hum >= 85) & (cloud >= 85)).astype(int)
    out["rain__tropical_moist"] = ((lat <= 25) & (dew >= 22) & (cloud >= 70)).astype(int)
    out["rain__falling_pressure"] = (dpc <= -4).astype(int)
    out["rain__low_pressure"] = (pres <= 1005).astype(int)
    out["rain__wet_dim_day"] = ((precip >= 1) & (solar <= 15) & (hum >= 75)).astype(int)
    out["rain__high_lat_autumn"] = ((lat >= 45) & (df["month"] >= 9) & (cloud >= 60)).astype(int)

    # ---- dry evidence ----
    out["dry__no_precip_today"] = ((precip.fillna(0) < 0.1) & (phours.fillna(0) == 0)).astype(int)
    out["dry__low_humidity"] = (hum <= 55).astype(int)
    out["dry__clear_sky"] = (cloud <= 25).astype(int)
    out["dry__high_pressure_rising"] = ((pres >= 1018) & (dpc >= 0)).astype(int)
    out["dry__hot_arid"] = ((tmax >= 33) & (hum <= 50)).astype(int)
    out["dry__low_dewpoint_spread"] = ((tmin - dew) >= 5).astype(int)
    out["dry__sunny"] = ((solar >= 22) & (precip.fillna(0) < 1)).astype(int)
    out["dry__pressure_rise_strong"] = ((dpc >= 4) & (lat < 60)).astype(int)

    return out
