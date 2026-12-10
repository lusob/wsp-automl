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
    lat = df["abs_latitude"]
    month = df["month"]

    # rising evidence
    out["rising__moderate_1d_rise_large_river"] = ((d1 > 1) & (d1 < 30) & (q > 50)).astype(int)
    out["rising__heavy_rain_tomorrow"] = (pt >= 8).astype(int)
    out["rising__rain_today_and_tomorrow"] = ((p0 >= 5) & (pt >= 5)).astype(int)
    out["rising__tropical_monsoon_big_river"] = ((lat < 25) & (q > 1000) & month.isin([7, 8, 9])).astype(int)
    out["rising__sustained_rise"] = ((d1 > 1) & (d3 > 2) & (d3 < 150)).astype(int)
    out["rising__wet_week_recent_rain"] = ((p7 >= 20) & (p3 >= 5) & (d1 > -10) & (q > 100)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__dry_now_and_tomorrow"] = ((p3 < 2) & (pt < 1) & ~((d1 > 1) & (d1 < 30))).astype(int)
    out["not_rising__flat_big_river"] = ((d1.abs() <= 0.5) & (q > 1000) & (lat > 25)).astype(int)
    out["not_rising__post_spike_recession"] = ((d1 > 100) | (d3 > 200)).astype(int)
    out["not_rising__tiny_flashy_stream"] = ((q < 10) & (pt < 5)).astype(int)
    out["not_rising__cold_late_season"] = ((month >= 10) & (lat > 40) & (pt < 5)).astype(int)
    out["not_rising__falling_3d_no_rain"] = ((d3 < -5) & (pt < 2) & (d1 <= 1)).astype(int)

    return out
