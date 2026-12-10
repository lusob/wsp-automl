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
    tmax = df["temp_max_c"]

    # --- rising evidence ---
    # Rising limb: increasing today and over 3 days, not a spike that is already falling
    out["rising__momentum_up"] = ((d1 > 3) & (d3 > 0) & (d1 < 80)).fillna(False).astype(int)
    # Heavy rain today or tomorrow
    out["rising__heavy_rain_now"] = ((pt >= 10) | (ptm >= 10)).fillna(False).astype(int)
    # Rain arriving after a dry-ish period on a falling/flat river (onset of response)
    out["rising__rain_after_recession"] = ((ptm >= 2) & (d1 <= 1) & (p3 < 10)).fillna(False).astype(int)
    # Wet week plus more rain coming
    out["rising__wet_week_more_rain"] = ((p7 >= 25) & (ptm >= 3)).fillna(False).astype(int)
    # Recent large jump after a falling 3-day trend (flood wave arriving)
    out["rising__wave_arriving"] = ((d1 > 20) & (d3 < 50)).fillna(False).astype(int)
    # Recent rain on a small/medium river with positive day change
    out["rising__recent_rain_small_river"] = ((p3 >= 15) & (d1 > 0) & (q < 500)).fillna(False).astype(int)

    # --- not_rising evidence ---
    # Recession: falling today
    out["not_rising__falling_today"] = (d1 < -2).fillna(False).astype(int)
    # Dry conditions: no rain last 3 days and none tomorrow
    out["not_rising__dry"] = ((p3 < 1) & (ptm < 1)).fillna(False).astype(int)
    # Large, slow river nearly flat (big basins change slowly)
    out["not_rising__large_flat_river"] = ((q > 1500) & (d1.abs() < 2)).fillna(False).astype(int)
    # Peak passed: big 3-day rise but 1-day change slowing/negative or very sharp spike
    out["not_rising__peak_passing"] = ((d3 > 50) & ((d1 < 15) | (d1 > 80))).fillna(False).astype(int)
    # Hot and dry: high evaporation, no rain
    out["not_rising__hot_dry"] = ((tmax > 33) & (pt < 1) & (ptm < 1)).fillna(False).astype(int)
    # Little rain tomorrow and falling 3-day trend
    out["not_rising__falling_trend_no_rain"] = ((d3 < -5) & (ptm < 2)).fillna(False).astype(int)
    # Very small flat river with no rain
    out["not_rising__tiny_dry_river"] = ((q < 5) & (p7 < 5)).fillna(False).astype(int)

    return out
