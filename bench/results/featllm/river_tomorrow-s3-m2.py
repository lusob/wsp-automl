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

    # rising evidence
    out["rising__moderate_rise_continuing"] = ((d1 > 1) & (d1 < 20) & (d3 > 3)).astype(int)
    out["rising__heavy_recent_rain"] = ((p3 >= 15) | (p7 >= 35)).astype(int)
    out["rising__rain_today_and_week"] = ((p0 >= 2) & (p7 >= 20)).astype(int)
    out["rising__heavy_rain_tomorrow"] = (pt >= 5).astype(int)
    out["rising__small_river_wet"] = ((q < 50) & (p3 >= 10)).astype(int)
    out["rising__large_river_gradual_rise"] = ((q > 1000) & (d1 > 1) & (d1 < 10) & (d3 > 0)).astype(int)
    out["rising__huge_jump_wet"] = ((d1 > 100) & (p3 > 5)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -0.5).astype(int)
    out["not_rising__falling_3d"] = (d3 < -3).astype(int)
    out["not_rising__flat"] = (d1.abs() <= 0.25).astype(int)
    out["not_rising__dry_week"] = ((p7 < 2) & (pt < 3)).astype(int)
    out["not_rising__no_rain_ahead"] = ((p0 < 1) & (pt < 0.5) & (p3 < 5)).astype(int)
    out["not_rising__hot_dry"] = ((df["temp_max_c"] > 30) & (p3 < 3)).astype(int)
    out["not_rising__spike_peaking"] = ((d1 > 20) & (d1 < 500) & (pt < 1)).astype(int)
    return out
