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
    solar = df["solar_radiation_mj_m2"]
    dew = df["dew_point_c"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    lat = df["abs_latitude"]

    # ---- rain rules ----
    out["rain__wet_today"] = ((precip >= 1.0) & (phours >= 4)).astype(int)
    out["rain__long_rain_hours"] = (phours >= 8).astype(int)
    out["rain__humid_overcast"] = ((hum >= 85) & (cloud >= 80)).astype(int)
    out["rain__falling_pressure_wet"] = ((dpc <= -1.5) & (precip > 0)).astype(int)
    out["rain__low_pressure"] = (pres <= 1008).astype(int)
    out["rain__dim_cloudy_day"] = ((solar < 9) & (cloud >= 85)).astype(int)
    out["rain__small_diurnal_range_humid"] = (((tmax - tmin) < 5) & (hum >= 80)).astype(int)
    out["rain__highlat_wet"] = ((lat >= 45) & (precip >= 0.3) & (cloud >= 45)).astype(int)

    # ---- dry rules ----
    out["dry__no_precip_today"] = ((precip.fillna(0) == 0) & (phours.fillna(0) == 0)).astype(int)
    out["dry__low_humidity"] = (hum < 60).astype(int)
    out["dry__clear_sky"] = (cloud < 30).astype(int)
    out["dry__high_pressure"] = (pres >= 1020).astype(int)
    out["dry__rising_pressure_dry"] = ((dpc >= 1.0) & (precip < 0.5)).astype(int)
    out["dry__large_diurnal_range"] = ((tmax - tmin) >= 12).astype(int)
    out["dry__low_dewpoint_spread"] = ((tmax - dew) >= 15).astype(int)
    out["dry__tropical_trace_only"] = ((lat < 15) & (precip <= 1.0) & (phours <= 4)).astype(int)

    return out
