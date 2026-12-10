import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    p = df["precip_today_mm"]
    ph = df["precip_hours_today"]
    hum = df["humidity_mean_pct"]
    cc = df["cloud_cover_pct"]
    dp = df["dew_point_c"]
    pr = df["pressure_msl_hpa"]
    dpr = df["pressure_change_24h_hpa"]
    rad = df["solar_radiation_mj_m2"]
    lat = df["abs_latitude"]
    month = df["month"]
    spread = df["temp_min_c"] - dp

    # rain rules
    out["rain__persistent_rain_hours"] = (ph >= 6).astype(int)
    out["rain__wet_today"] = (p >= 3).astype(int)
    out["rain__humid_cloudy"] = ((hum >= 80) & (cc >= 60)).astype(int)
    out["rain__tropical_moist"] = ((lat < 25) & (dp >= 23) & (hum >= 78)).astype(int)
    out["rain__low_pressure_cloudy"] = ((pr <= 1008) & (cc >= 50)).astype(int)
    out["rain__falling_pressure_humid"] = ((dpr <= -3) & (hum >= 70)).astype(int)
    out["rain__overcast_low_sun"] = ((cc >= 75) & (rad < 18)).astype(int)

    # dry rules
    out["dry__no_rain_low_humidity"] = ((p.fillna(0) < 0.5) & (hum < 55)).astype(int)
    out["dry__clear_sky"] = (cc <= 10).astype(int)
    out["dry__high_pressure"] = ((pr >= 1018) & (cc < 40)).astype(int)
    out["dry__rising_pressure"] = ((dpr >= 3) & (p.fillna(0) < 1)).astype(int)
    out["dry__large_dewpoint_spread"] = (spread >= 8).astype(int)
    out["dry__sunny_day"] = ((rad >= 25) & (cc < 30)).astype(int)
    out["dry__low_latitude_dry_season"] = ((lat < 25) & (month >= 10) & (hum < 70)).astype(int)
    out["dry__no_precip_hours"] = ((ph.fillna(0) == 0) & (cc < 30)).astype(int)
    return out
