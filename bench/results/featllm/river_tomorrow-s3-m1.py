import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    q = df["discharge_today_m3s"]
    d1 = df["discharge_change_1d_pct"]
    d3 = df["discharge_change_3d_pct"]
    p0 = df["precip_today_mm"]
    p3 = df["precip_last3d_mm"]
    p7 = df["precip_last7d_mm"]
    pt = df["precip_tomorrow_mm"]

    # rising evidence
    out["rising__momentum_1d_and_3d"] = ((d1 > 1) & (d3 > 2) & (d1 < 30)).astype(int)
    out["rising__wet_week"] = (p7 > 30).astype(int)
    out["rising__heavy_rain_today"] = (p0 >= 5).astype(int)
    out["rising__recent_rain_and_tomorrow"] = ((p3 > 10) & (pt > 1)).astype(int)
    out["rising__large_river_accelerating"] = ((q > 500) & (d1 > 1)).astype(int)
    out["rising__wet_week_rising_1d"] = ((p7 > 10) & (d1 > 2)).astype(int)
    out["rising__surge_from_low_base"] = ((d1 > 100) & (p3 > 5)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__falling_3d"] = (d3 < -3).astype(int)
    out["not_rising__flat_large_river"] = ((d1.abs() < 0.5) & (d3.abs() < 1)).astype(int)
    out["not_rising__dry_week"] = (p7 < 3).astype(int)
    out["not_rising__dry_3d_no_rain_tomorrow"] = ((p3 < 3) & (pt < 1)).astype(int)
    out["not_rising__peak_after_big_3d_rise"] = ((d3 > 25) & (d3 < 1000) & (p0 < 1) & (pt < 1)).astype(int)
    out["not_rising__tiny_river_low_rain"] = ((q < 10) & (p3 < 10)).astype(int)
    return out
