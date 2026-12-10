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
    pchg = df["pressure_change_24h_hpa"]
    pres = df["pressure_msl_hpa"]
    rad = df["solar_radiation_mj_m2"]
    tmax = df["temp_max_c"]

    # --- rain rules ---
    out["rain__tropical_humid_cloudy"] = ((lat < 15) & (hum >= 80) & (cloud >= 85)).astype(int)
    out["rain__heavy_rain_today"] = ((ptoday >= 10) & (phours >= 10) & (hum >= 75)).astype(int)
    out["rain__falling_pressure"] = (pchg <= -5).astype(int)
    out["rain__low_pressure"] = (pres < 1005).astype(int)
    out["rain__very_humid_overcast"] = ((hum >= 88) & (cloud >= 80)).astype(int)
    out["rain__warm_moist_air"] = ((dpt >= 22) & (hum >= 65)).astype(int)
    out["rain__dark_wet_day"] = ((rad < 8) & (cloud >= 80)).astype(int)
    out["rain__long_rain_today"] = ((phours >= 15)).astype(int)

    # --- dry rules ---
    out["dry__low_humidity"] = (hum < 55).astype(int)
    out["dry__clear_sky"] = (cloud < 20).astype(int)
    out["dry__no_rain_today_dry_air"] = ((ptoday <= 0.1) & (hum < 70)).astype(int)
    out["dry__hot_desert"] = ((tmax >= 30) & (hum < 50)).astype(int)
    out["dry__rising_high_pressure"] = ((pchg >= 3) & (pres >= 1018) & (cloud < 70)).astype(int)
    out["dry__low_dew_point"] = (dpt < 10).astype(int) & (cloud < 60).astype(int)
    out["dry__sunny_day"] = ((rad >= 20) & (ptoday < 1)).astype(int)
    out["dry__no_rain_today"] = ((ptoday == 0) & (phours == 0)).astype(int)

    return out
