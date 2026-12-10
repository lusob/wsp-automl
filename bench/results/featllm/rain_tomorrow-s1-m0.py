import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    precip = df["precip_today_mm"]
    phours = df["precip_hours_today"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    pchg = df["pressure_change_24h_hpa"]
    pres = df["pressure_msl_hpa"]
    solar = df["solar_radiation_mj_m2"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    dew = df["dew_point_c"]
    lat = df["abs_latitude"]

    # ---- rain rules ----
    out["rain__wet_today"] = ((precip >= 1.0) | (phours >= 4)).astype(int)
    out["rain__humid_overcast"] = ((hum >= 80) & (cloud >= 80)).astype(int)
    out["rain__pressure_falling"] = (pchg <= -1.5).astype(int)
    out["rain__low_pressure"] = (pres <= 1010).astype(int)
    out["rain__dim_cloudy_day"] = ((cloud >= 85) & (solar < 11)).astype(int)
    out["rain__midlat_wet_season"] = (
        (lat >= 45) & (df["month"] >= 9) & (hum >= 75) & (cloud >= 60)
    ).astype(int)
    out["rain__long_rain_hours"] = (phours >= 8).astype(int)
    out["rain__saturated_air"] = ((tmin - dew).abs() <= 1.5).astype(int)

    # ---- dry rules ----
    out["dry__no_rain_today"] = ((precip.fillna(0) < 0.2) & (phours.fillna(0) <= 1)).astype(int)
    out["dry__clear_sky"] = (cloud <= 30).astype(int)
    out["dry__high_pressure_rising"] = ((pres >= 1018) & (pchg >= 0.5)).astype(int)
    out["dry__low_humidity"] = (hum <= 60).astype(int)
    out["dry__large_diurnal_range"] = ((tmax - tmin) >= 12).astype(int)
    out["dry__sunny"] = ((solar >= 20) & (cloud < 50)).astype(int)
    out["dry__dry_air_dewpoint_gap"] = ((tmax - dew) >= 18).astype(int)
    out["dry__calm_high_pressure"] = ((pres >= 1020) & (df["wind_max_kmh"] <= 12)).astype(int)

    return out
