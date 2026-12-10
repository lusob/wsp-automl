import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ---- rain rules ----
    out["rain__long_rain_today"] = (df["precip_hours_today"] >= 12).astype(int)
    out["rain__humid_overcast"] = ((df["humidity_mean_pct"] >= 85) & (df["cloud_cover_pct"] >= 80)).astype(int)
    out["rain__falling_pressure_cloudy"] = ((df["pressure_change_24h_hpa"] <= -5) & (df["cloud_cover_pct"] >= 50)).astype(int)
    out["rain__low_pressure"] = (df["pressure_msl_hpa"] < 1003).astype(int)
    out["rain__tropical_moist"] = ((df["abs_latitude"] < 15) & (df["dew_point_c"] >= 22) & (df["cloud_cover_pct"] >= 70)).astype(int)
    out["rain__heavy_rain_cloudy"] = ((df["precip_today_mm"] >= 10) & (df["cloud_cover_pct"] >= 70)).astype(int)
    out["rain__low_solar_wet"] = ((df["solar_radiation_mj_m2"] < 10) & (df["precip_today_mm"] >= 1)).astype(int)
    out["rain__high_lat_autumn_cloudy"] = ((df["abs_latitude"] >= 40) & (df["month"] >= 10) & (df["cloud_cover_pct"] >= 75)).astype(int)

    # ---- dry rules ----
    out["dry__no_rain_clear"] = ((df["precip_today_mm"] == 0) & (df["cloud_cover_pct"] < 35)).astype(int)
    out["dry__low_humidity"] = (df["humidity_mean_pct"] < 55).astype(int)
    out["dry__rising_pressure_high"] = ((df["pressure_change_24h_hpa"] > 1) & (df["pressure_msl_hpa"] >= 1015) & (df["precip_today_mm"] < 1)).astype(int)
    out["dry__high_solar_no_rain"] = ((df["solar_radiation_mj_m2"] >= 20) & (df["precip_today_mm"] < 0.5)).astype(int)
    out["dry__subtropical_dry_season"] = ((df["abs_latitude"].between(25, 35)) & (df["precip_today_mm"] == 0) & (df["humidity_mean_pct"] < 70)).astype(int)
    out["dry__large_dew_depression"] = ((df["temp_max_c"] - df["dew_point_c"]) >= 15).astype(int)
    out["dry__no_rain_hours"] = ((df["precip_hours_today"] == 0) & (df["humidity_mean_pct"] < 75)).astype(int)

    return out
