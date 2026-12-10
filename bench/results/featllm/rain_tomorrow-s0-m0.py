import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    rh = df["humidity_mean_pct"]
    dew = df["dew_point_c"]
    cc = df["cloud_cover_pct"]
    p = df["precip_today_mm"]
    ph = df["precip_hours_today"]
    pmsl = df["pressure_msl_hpa"]
    dp = df["pressure_change_24h_hpa"]
    tmax = df["temp_max_c"]
    tmin = df["temp_min_c"]
    m = df["month"]

    # ---- rain evidence ----
    out["rain__tropical_humid"] = ((lat < 25) & (dew >= 18) & (rh >= 55)).astype(int)
    out["rain__long_rain_today"] = ((ph >= 8) & (rh >= 75)).astype(int)
    out["rain__falling_pressure_wet"] = ((dp <= -2) & (rh >= 75) & (cc >= 50)).astype(int)
    out["rain__low_pressure_overcast"] = ((pmsl < 1010) & (cc >= 70)).astype(int)
    out["rain__deep_tropics"] = ((lat < 10) & (rh >= 55)).astype(int)
    out["rain__warm_moist_convective"] = ((tmin >= 20) & (dew >= 20) & (p >= 1)).astype(int)
    out["rain__saturated_cloudy"] = ((rh >= 85) & (cc >= 80) & (dp < 3)).astype(int)
    out["rain__monsoon_season"] = ((lat >= 15) & (lat < 30) & (m <= 9) & (rh >= 70)).astype(int)

    # ---- dry evidence ----
    out["dry__low_humidity"] = (rh < 50).astype(int)
    out["dry__no_rain_clearish"] = ((p.fillna(0) == 0) & (cc < 40)).astype(int)
    out["dry__high_pressure"] = (pmsl >= 1022).astype(int)
    out["dry__rising_pressure"] = ((dp >= 3) & (lat >= 30)).astype(int)
    out["dry__low_dew_point"] = ((dew < 8) & (lat >= 25)).astype(int)
    out["dry__no_rain_today_midlat"] = ((p.fillna(0) < 0.5) & (lat >= 30)).astype(int)
    out["dry__large_diurnal_range"] = (((tmax - tmin) >= 12) & (rh < 65)).astype(int)
    out["dry__cold_still"] = ((tmax < 5) & (ph.fillna(0) < 3)).astype(int)

    return out
