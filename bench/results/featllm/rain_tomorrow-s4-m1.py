import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    precip = df["precip_today_mm"]
    phours = df["precip_hours_today"]
    hum = df["humidity_mean_pct"]
    cloud = df["cloud_cover_pct"]
    dew = df["dew_point_c"]
    pchg = df["pressure_change_24h_hpa"]
    pres = df["pressure_msl_hpa"]
    solar = df["solar_radiation_mj_m2"]
    lat = df["abs_latitude"]
    month = df["month"]
    spread = df["temp_min_c"] - dew

    # Rain rules
    out["rain__persistent_rain_hours"] = (phours >= 6).astype(int)
    out["rain__wet_humid_day"] = ((precip >= 2) & (hum >= 75)).astype(int)
    out["rain__overcast_humid"] = ((cloud >= 60) & (hum >= 78)).astype(int)
    out["rain__tropical_moist_air"] = ((lat < 30) & (dew >= 22) & (hum >= 70)).astype(int)
    out["rain__monsoon_season_wet"] = ((lat < 30) & (month.isin([7, 8, 9])) & (precip > 0) & (hum >= 70)).astype(int)
    out["rain__falling_pressure_cloudy"] = ((pchg <= -2) & (cloud >= 40)).astype(int)
    out["rain__low_pressure_moist"] = ((pres <= 1008) & (hum >= 75)).astype(int)
    out["rain__saturated_low_spread"] = ((spread <= 1.5) & (cloud >= 50)).astype(int)

    # Dry rules
    out["dry__no_rain_clear"] = ((precip.fillna(0) == 0) & (cloud <= 25)).astype(int)
    out["dry__low_humidity"] = (hum <= 50).astype(int)
    out["dry__high_pressure"] = ((pres >= 1019) & (precip.fillna(0) < 1)).astype(int)
    out["dry__rising_pressure_dry"] = ((pchg >= 3) & (hum < 80) & (precip.fillna(0) < 1)).astype(int)
    out["dry__strong_sun"] = ((solar >= 25) & (cloud <= 30)).astype(int)
    out["dry__dry_air_mass"] = ((dew <= 10) & (cloud <= 40)).astype(int)
    out["dry__hot_desert_like"] = ((df["temp_max_c"] >= 36) & (hum <= 60) & (precip.fillna(0) == 0)).astype(int)
    out["dry__light_trace_only"] = ((precip.fillna(0) < 1) & (phours.fillna(0) <= 1) & (cloud < 60) & (hum < 70)).astype(int)
    return out
