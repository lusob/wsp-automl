import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    d1 = df["discharge_change_1d_pct"]
    d3 = df["discharge_change_3d_pct"]
    q = df["discharge_today_m3s"]
    p0 = df["precip_today_mm"]
    p3 = df["precip_last3d_mm"]
    p7 = df["precip_last7d_mm"]
    pt = df["precip_tomorrow_mm"]
    t = df["temp_max_c"]
    m = df["month"]
    lat = df["abs_latitude"]

    # rising rules
    out["rising__moderate_rise_1d"] = ((d1 > 1) & (d1 < 20)).astype(int)
    out["rising__rise_1d_and_3d"] = ((d1 > 0.5) & (d3 > 3)).astype(int)
    out["rising__heavy_recent_rain"] = ((p7 > 35) | (p3 > 15)).astype(int)
    out["rising__rain_today_and_week"] = ((p0 > 2) & (p7 > 20)).astype(int)
    out["rising__huge_surge"] = (d3 > 1000).astype(int)
    out["rising__autumn_wet_midlat"] = ((m >= 10) & (lat > 40) & (p7 > 5) & (d1 > -1)).astype(int)
    out["rising__monsoon_season_big_river"] = ((lat < 20) & (m.isin([7, 8])) & (d1 > 0)).astype(int)

    # not_rising rules
    out["not_rising__falling_1d"] = (d1 < -0.5).astype(int)
    out["not_rising__falling_3d"] = (d3 < -3).astype(int)
    out["not_rising__flat_zero"] = (d1.abs() < 0.05).astype(int)
    out["not_rising__dry_week"] = ((p7 < 2) & (pt < 2)).astype(int)
    out["not_rising__hot_dry"] = ((t > 30) & (p3 < 1)).astype(int)
    out["not_rising__post_peak_spike"] = ((d1 > 20) & (d1 < 1000) & (p0 < 5)).astype(int)
    out["not_rising__little_rain_no_rise"] = ((p3 < 5) & (d1 <= 1)).astype(int)
    return out
