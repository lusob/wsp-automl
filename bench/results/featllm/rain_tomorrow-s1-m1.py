import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    ph = df["precip_hours_today"]
    pr = df["precip_today_mm"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    sol = df["solar_radiation_mj_m2"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    dew = df["dew_point_c"]
    wind = df["wind_max_kmh"]

    # rain rules
    out["rain__long_rain_today"] = (ph >= 8).astype(int)
    out["rain__humid_overcast"] = ((hum >= 85) & (cloud >= 85)).astype(int)
    out["rain__falling_pressure"] = ((dp <= -1.5) & (hum >= 55)).astype(int)
    out["rain__low_pressure"] = (p <= 1008).astype(int)
    out["rain__heavy_rain_today"] = (pr >= 5).astype(int)
    out["rain__dim_cloudy_day"] = ((sol <= 9) & (cloud >= 80)).astype(int)
    out["rain__windy_wet"] = ((wind >= 20) & (pr >= 1)).astype(int)
    out["rain__midlat_cloudy"] = ((lat >= 45) & (cloud >= 90)).astype(int)

    # dry rules
    out["dry__no_rain_today"] = ((pr.fillna(0) == 0) & (ph.fillna(0) == 0)).astype(int)
    out["dry__low_humidity"] = (hum <= 60).astype(int)
    out["dry__clear_sky"] = (cloud <= 30).astype(int)
    out["dry__high_pressure"] = (p >= 1020).astype(int)
    out["dry__rising_pressure"] = ((dp >= 1.5) & (cloud <= 60)).astype(int)
    out["dry__large_dewpoint_depression"] = ((tmax - dew) >= 15).astype(int)
    out["dry__sunny"] = (sol >= 20).astype(int)
    out["dry__big_diurnal_range"] = ((tmax - tmin) >= 12).astype(int)
    return out
