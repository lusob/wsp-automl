import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    d1 = df["discharge_change_1d_pct"]
    d3 = df["discharge_change_3d_pct"]
    pt = df["precip_today_mm"]
    p3 = df["precip_last3d_mm"]
    p7 = df["precip_last7d_mm"]
    ptm = df["precip_tomorrow_mm"]
    q = df["discharge_today_m3s"]
    temp = df["temp_max_c"]
    month = df["month"]

    # --- rising evidence ---
    out["rising__strong_1d_rise"] = (d1 > 5).astype(int)
    out["rising__mild_positive_momentum"] = ((d1 > 0.5) & (d1 < 5)).astype(int)
    out["rising__rain_today_and_tomorrow"] = ((pt > 5) & (ptm > 5)).astype(int)
    out["rising__heavy_rain_today"] = (pt > 10).astype(int)
    out["rising__tomorrow_heavy_rain"] = (ptm > 10).astype(int)
    out["rising__wet_week_rising_1d"] = ((p7 > 20) & (d1 > 0)).astype(int)
    out["rising__accelerating"] = ((d1 > 0) & (d3 > 0) & (d1 > d3 / 3)).astype(int)

    # --- not_rising evidence ---
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    out["not_rising__falling_3d"] = (d3 < -5).astype(int)
    out["not_rising__dry_week"] = ((p7.fillna(0) < 2) & (ptm.fillna(0) < 2) & (d1 < 1)).astype(int)
    out["not_rising__no_rain_today_tomorrow"] = ((pt.fillna(0) < 1) & (ptm.fillna(0) < 1) & (d1 <= 0.5)).astype(int)
    out["not_rising__flat_large_river"] = ((q > 500) & (d1.abs() < 1)).astype(int)
    out["not_rising__recession_after_peak"] = ((d1 < 0) & (d3 > 5)).astype(int) | ((d1 > 0) & (d3 < -30)).astype(int)
    out["not_rising__cold_late_season"] = ((month >= 10) & (temp < 18) & (d1 <= 0.5)).astype(int)
    out["not_rising__hot_dry"] = ((temp > 35) & (pt.fillna(0) < 1) & (d1 < 1)).astype(int)

    return out
