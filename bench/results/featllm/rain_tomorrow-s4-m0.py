import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f = lambda s: s.fillna(np.nan)

    # --- rain evidence ---
    out["rain__persistent_rain_today"] = ((df["precip_today_mm"] >= 3) & (df["precip_hours_today"] >= 6)).fillna(False).astype(int)
    out["rain__humid_cloudy"] = ((df["humidity_mean_pct"] >= 78) & (df["cloud_cover_pct"] >= 60)).fillna(False).astype(int)
    out["rain__tropical_moist"] = ((df["dew_point_c"] >= 22) & (df["humidity_mean_pct"] >= 75)).fillna(False).astype(int)
    out["rain__low_pressure"] = (df["pressure_msl_hpa"] <= 1008).fillna(False).astype(int)
    out["rain__falling_pressure_moist"] = ((df["pressure_change_24h_hpa"] <= -2.5) & (df["humidity_mean_pct"] >= 60)).fillna(False).astype(int)
    out["rain__many_rain_hours"] = (df["precip_hours_today"] >= 10).fillna(False).astype(int)
    out["rain__overcast_low_sun"] = ((df["cloud_cover_pct"] >= 75) & (df["solar_radiation_mj_m2"] <= 18)).fillna(False).astype(int)

    # --- dry evidence ---
    out["dry__no_rain_low_humidity"] = ((df["precip_today_mm"] < 0.5) & (df["humidity_mean_pct"] < 55)).fillna(False).astype(int)
    out["dry__clear_sky"] = (df["cloud_cover_pct"] <= 20).fillna(False).astype(int)
    out["dry__high_pressure"] = (df["pressure_msl_hpa"] >= 1020).fillna(False).astype(int)
    out["dry__rising_pressure_no_rain"] = ((df["pressure_change_24h_hpa"] >= 1) & (df["precip_today_mm"] < 1)).fillna(False).astype(int)
    out["dry__low_dew_point"] = (df["dew_point_c"] <= 8).fillna(False).astype(int)
    out["dry__sunny_hot"] = ((df["solar_radiation_mj_m2"] >= 25) & (df["temp_max_c"] >= 30)).fillna(False).astype(int)
    out["dry__no_rain_today"] = (df["precip_hours_today"] == 0).fillna(False).astype(int)

    return out
