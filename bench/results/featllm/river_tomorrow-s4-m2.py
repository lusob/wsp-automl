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
    t = df["temp_max_c"]
    q = df["discharge_today_m3s"]

    # rising evidence
    out["rising__momentum_1d_up"] = (d1 > 1.0).astype(int)
    out["rising__momentum_3d_up_and_1d_nonneg"] = ((d3 > 3.0) & (d1 >= 0)).astype(int)
    out["rising__heavy_recent_rain"] = ((p3 >= 15) | (p0 >= 8)).astype(int)
    out["rising__wet_week_and_rain_today"] = ((p7 >= 20) & (p0 >= 1.5) & (d1 > -5)).astype(int)
    out["rising__rain_today_and_tomorrow"] = ((p0 >= 3) & (pt >= 1)).astype(int)
    out["rising__cool_wet_season"] = ((t < 20) & (p3 >= 5) & (d1 > -3)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -1.0).astype(int)
    out["not_rising__falling_3d"] = (d3 < -5.0).astype(int)
    out["not_rising__dry_week"] = ((p7 < 2) & (pt < 1)).astype(int)
    out["not_rising__dry_today_and_tomorrow"] = ((p0 < 0.5) & (pt < 0.5) & (p3 < 5)).astype(int)
    out["not_rising__hot_dry"] = ((t > 32) & (p3 < 5)).astype(int)
    out["not_rising__steep_recession"] = (d1 < -10).astype(int)
    out["not_rising__flat_large_river"] = ((d1.abs() < 0.5) & (q > 1000) & (p0 < 3)).astype(int)
    return out
