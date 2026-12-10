import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ---- rain evidence ----
    # Persistence: rained substantially today with many rain hours
    out["rain__long_rain_today"] = (df["precip_hours_today"] >= 8).astype(int)
    # Very humid and overcast
    out["rain__humid_overcast"] = ((df["humidity_mean_pct"] >= 85) & (df["cloud_cover_pct"] >= 80)).astype(int)
    # Falling pressure with clouds (approaching system)
    out["rain__falling_pressure_cloudy"] = ((df["pressure_change_24h_hpa"] <= -2) & (df["cloud_cover_pct"] >= 50)).astype(int)
    # Tropical moist regime: low latitude, high dew point
    out["rain__tropical_moist"] = ((df["abs_latitude"] <= 25) & (df["dew_point_c"] >= 20)).astype(int)
    # Low pressure system
    out["rain__low_pressure"] = (df["pressure_msl_hpa"] <= 1008).astype(int)
    # Some rain today plus mostly cloudy
    out["rain__wet_cloudy"] = ((df["precip_today_mm"] >= 1) & (df["cloud_cover_pct"] >= 70)).astype(int)
    # High-latitude autumn with rain today (stormy season)
    out["rain__highlat_autumn_wet"] = ((df["abs_latitude"] >= 55) & (df["month"] >= 9) & (df["precip_today_mm"] >= 1)).astype(int)

    # ---- dry evidence ----
    # No rain today
    out["dry__no_rain_today"] = (df["precip_today_mm"].fillna(0) < 0.2).astype(int)
    # Dry air
    out["dry__low_humidity"] = (df["humidity_mean_pct"] <= 45).astype(int)
    # High pressure
    out["dry__high_pressure"] = (df["pressure_msl_hpa"] >= 1020).astype(int)
    # Rising pressure strongly (clearing after front)
    out["dry__rising_pressure"] = (df["pressure_change_24h_hpa"] >= 3).astype(int)
    # Clear skies
    out["dry__clear_sky"] = (df["cloud_cover_pct"] <= 30).astype(int)
    # Large dew-point depression (dry air mass)
    out["dry__big_dewpoint_depression"] = ((df["temp_max_c"] - df["dew_point_c"]) >= 18).astype(int)
    # High solar radiation and no rain
    out["dry__sunny_no_rain"] = ((df["solar_radiation_mj_m2"] >= 20) & (df["precip_hours_today"].fillna(0) <= 1)).astype(int)

    return out
