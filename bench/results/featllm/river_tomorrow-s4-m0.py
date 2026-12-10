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
    lat = df["abs_latitude"]

    # rising evidence
    out["rising__momentum_1d"] = (d1 > 0.5).astype(int)
    out["rising__momentum_3d_and_1d"] = ((d3 > 2) & (d1 > 0)).astype(int)
    out["rising__heavy_recent_rain"] = (p3 > 15).astype(int)
    out["rising__rain_today"] = (p0 > 5).astype(int)
    out["rising__wet_week_large_river"] = ((p7 > 20) & (q > 500) & (d1 > -1)).astype(int)
    out["rising__rain_today_and_tomorrow"] = ((p0 > 1) & (pt > 1) & (d1 > -5)).astype(int)
    out["rising__small_river_rain_burst"] = ((q < 50) & (p3 > 8)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__falling_3d"] = (d3 < -3).astype(int)
    out["not_rising__dry_3d"] = (p3 < 1).astype(int)
    out["not_rising__dry_week"] = (p7 < 2).astype(int)
    out["not_rising__hot_dry_season"] = ((t > 33) & (p3 < 2)).astype(int)
    out["not_rising__flat_no_rain"] = ((d1.abs() < 0.5) & (p0 < 2)).astype(int)
    out["not_rising__sharp_recession"] = (d1 < -10).astype(int)
    out["not_rising__tropical_late_season_recession"] = ((lat < 20) & (df["month"] >= 10) & (d1 < 0)).astype(int)

    return out
