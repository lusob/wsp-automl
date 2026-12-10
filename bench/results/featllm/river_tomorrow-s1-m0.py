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

    # rising evidence
    out["rising__strong_rise_both"] = ((d1 > 5) & (d3 > 5)).astype(int)
    out["rising__heavy_rain_tomorrow"] = (pt >= 5).astype(int)
    out["rising__wet_3d_and_today"] = ((p3 >= 10) & (p0 >= 5)).astype(int)
    out["rising__mild_rise_continuing"] = ((d1 > 0.5) & (d1 < 20) & (d3 > -1)).astype(int)
    out["rising__heavy_rain_week_rising"] = ((p7 >= 50) & (d1 > 0)).astype(int)
    out["rising__rain_today_and_tomorrow"] = ((p0 >= 3) & (pt >= 3)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__falling_3d"] = (d3 < -5).astype(int)
    out["not_rising__dry_week"] = ((p7 < 2) & (pt < 1)).astype(int)
    out["not_rising__flat_large_river"] = ((q > 1000) & (d1.abs() < 1) & (pt < 3)).astype(int)
    out["not_rising__hot_dry"] = ((t > 30) & (p3 < 1) & (pt < 1)).astype(int)
    out["not_rising__spike_receding"] = ((d1 > 20) & (pt < 5) & (p0 < 15)).astype(int)
    out["not_rising__no_rain_now_or_next"] = ((p0 < 0.5) & (pt < 0.5) & (d1 <= 1)).astype(int)
    return out
