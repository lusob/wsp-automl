import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    ptoday = df["precip_today_mm"]
    phours = df["precip_hours_today"]
    dpt = df["dew_point_c"]
    pres = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    solar = df["solar_radiation_mj_m2"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]

    # --- rain evidence ---
    out["rain__long_rain_today"] = (phours >= 8).astype(int)
    out["rain__wet_humid_cloudy"] = ((ptoday >= 1) & (hum >= 80) & (cloud >= 70)).astype(int)
    out["rain__tropical_moist"] = ((lat < 25) & (dpt >= 22) & (hum >= 75)).astype(int)
    out["rain__falling_pressure_cloudy"] = ((dp <= -2) & (cloud >= 60) & (hum >= 70)).astype(int)
    out["rain__low_pressure"] = (pres <= 1008).astype(int)
    out["rain__very_humid_overcast"] = ((hum >= 85) & (cloud >= 80)).astype(int)
    out["rain__equatorial_rain_today"] = ((lat < 10) & (ptoday >= 1)).astype(int)

    # --- dry evidence ---
    out["dry__no_rain_today"] = ((ptoday < 0.2) | (phours == 0)).astype(int)
    out["dry__low_humidity"] = (hum < 60).astype(int)
    out["dry__clear_sky"] = (cloud < 35).astype(int)
    out["dry__high_pressure"] = (pres >= 1020).astype(int)
    out["dry__rising_pressure"] = (dp >= 3).astype(int)
    out["dry__dry_air_dewpoint"] = ((tmax - dpt) >= 15).astype(int)
    out["dry__sunny_day"] = ((solar >= 20) & (cloud < 60) & (ptoday < 1)).astype(int)
    return out
