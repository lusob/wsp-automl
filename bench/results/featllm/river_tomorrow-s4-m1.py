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
    tmax = df["temp_max_c"]

    # rising evidence
    out["rising__momentum_1d_up"] = (d1 > 1).astype(int)
    out["rising__momentum_3d_up"] = ((d3 > 3) & (d1 > -2)).astype(int)
    out["rising__heavy_rain_today"] = (p0 >= 5).astype(int)
    out["rising__wet_last3d"] = (p3 >= 10).astype(int)
    out["rising__wet_week_recent_rise"] = ((p7 >= 12) & (d1 > 0)).astype(int)
    out["rising__rain_tomorrow_wet_soil"] = ((pt >= 5) & (p3 >= 5)).astype(int)
    out["rising__accelerating"] = ((d1 > 0) & (d3 > 0) & (d1 > d3 / 3)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__falling_3d"] = (d3 < -3).astype(int)
    out["not_rising__dry_week"] = (p7 < 2).astype(int)
    out["not_rising__dry_3d_no_rain_tomorrow"] = ((p3 < 1) & (pt < 1)).astype(int)
    out["not_rising__flat_large_river"] = ((d1.abs() <= 0.5) & (q > 1000)).astype(int)
    out["not_rising__hot_dry_recession"] = ((tmax > 33) & (p3 < 5) & (d1 <= 0)).astype(int)
    out["not_rising__sharp_recession_small"] = ((d1 < -10) & (q < 100)).astype(int)
    return out
