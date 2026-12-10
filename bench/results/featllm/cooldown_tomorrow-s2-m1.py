import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ---- Evidence for 'cooler' (tomorrow's max at least 2 C lower) ----
    # A warm spike today tends to revert toward normal tomorrow
    out["cooler__warm_spike_today"] = (df["temp_max_change_24h_c"] >= 1.5).astype(int)
    # Falling pressure at mid/high latitude: a front is approaching
    out["cooler__pressure_falling_midlat"] = (
        (df["pressure_change_24h_hpa"] <= -2) & (df["abs_latitude"] >= 30)
    ).astype(int)
    # Low absolute pressure: a trough or cyclone is nearby
    out["cooler__low_pressure"] = (df["pressure_msl_hpa"] <= 1008).astype(int)
    # Large diurnal range under clear skies, often warm pre-frontal air
    out["cooler__big_diurnal_range"] = (
        (df["temp_max_c"] - df["temp_min_c"] >= 9) & (df["abs_latitude"] >= 25)
    ).astype(int)
    # Autumn at higher latitude: seasonal cooling makes drops more likely
    out["cooler__autumn_highlat"] = (
        (df["month"] >= 9) & (df["abs_latitude"] >= 40) & (df["temp_max_change_24h_c"] > 0)
    ).astype(int)
    # Warm, humid summer day with rising temps, a pre-storm setup
    out["cooler__warm_humid_rising"] = (
        (df["dew_point_c"] >= 15) & (df["temp_max_change_24h_c"] > 1) & (df["abs_latitude"] >= 30)
    ).astype(int)

    # ---- Evidence for 'not' ----
    # Tropics: little day-to-day variability
    out["not__tropical"] = (df["abs_latitude"] < 23.5).astype(int)
    # Already cooled today, so a further 2 C drop is less likely
    out["not__already_cooled"] = (df["temp_max_change_24h_c"] <= -1).astype(int)
    # Rising or high pressure: settled conditions after a front
    out["not__pressure_rising"] = (df["pressure_change_24h_hpa"] >= 3).astype(int)
    out["not__high_pressure"] = (df["pressure_msl_hpa"] >= 1020).astype(int)
    # Overcast and wet: max already suppressed, less room to drop
    out["not__overcast_wet"] = (
        (df["cloud_cover_pct"] >= 80) & (df["precip_today_mm"] >= 1)
    ).astype(int)
    # Small diurnal range: maritime or cloudy, stable
    out["not__small_diurnal_range"] = ((df["temp_max_c"] - df["temp_min_c"]) <= 5).astype(int)
    # Steady temperatures today
    out["not__steady_temps"] = (df["temp_max_change_24h_c"].abs() <= 0.8).astype(int)

    return out
