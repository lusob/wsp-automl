import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    d1 = df["discharge_change_1d_pct"]
    d3 = df["discharge_change_3d_pct"]
    p0 = df["precip_today_mm"]
    p3 = df["precip_last3d_mm"]
    p7 = df["precip_last7d_mm"]
    pt = df["precip_tomorrow_mm"]
    q = df["discharge_today_m3s"]
    t = df["temp_max_c"]

    # --- rising evidence ---
    out["rising__strong_1d_rise"] = (d1 > 5).astype(int)
    out["rising__rain_today_and_tomorrow"] = ((p0 > 5) & (pt > 3)).astype(int)
    out["rising__heavy_rain_tomorrow"] = (pt > 10).astype(int)
    out["rising__accelerating_rise"] = ((d1 > 2) & (d1 > d3 / 3)).astype(int)
    out["rising__wet_week_rising_now"] = ((p7 > 20) & (d1 > 0)).astype(int)
    out["rising__small_river_rain_forecast"] = ((q < 50) & (pt > 5)).astype(int)
    out["rising__recent_rain_turning_up"] = ((p3 > 10) & (d1 > 0) & (d3 < 0)).astype(int)

    # --- not_rising evidence ---
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__dry_week"] = ((p7 < 5) & (pt < 2)).astype(int)
    out["not_rising__no_rain_tomorrow_or_today"] = ((p0 < 1) & (pt < 1)).astype(int)
    out["not_rising__large_river_stable"] = ((q > 1500) & (d1.abs() < 2)).astype(int)
    out["not_rising__falling_3d"] = (d3 < -5).astype(int)
    out["not_rising__hot_dry"] = ((t > 30) & (p3 < 5)).astype(int)
    out["not_rising__peak_passing"] = ((d3 > 30) & (d1 < 5)).astype(int)

    return out.fillna(0).astype(int)
