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

    # rising evidence
    out["rising__momentum_up_1d"] = (d1 > 1).astype(int)
    out["rising__momentum_up_1d_and_3d"] = ((d1 > 0.5) & (d3 > 0)).astype(int)
    out["rising__heavy_rain_today"] = (pt >= 10).astype(int)
    out["rising__rain_tomorrow_wet"] = ((ptm >= 5) & (p3 >= 5)).astype(int)
    out["rising__big_surge_3d"] = (d3 > 50).astype(int)
    out["rising__rain_today_small_river"] = ((pt >= 5) & (q < 50)).astype(int)
    out["rising__wet_week_rain_continuing"] = ((p7 >= 50) & (ptm >= 5) & (d1 > 0)).astype(int)

    # not_rising evidence
    out["not_rising__falling_1d"] = (d1 < -0.5).astype(int)
    out["not_rising__falling_3d"] = (d3 < -5).astype(int)
    out["not_rising__dry_week"] = ((p7 < 3) & (ptm < 2)).astype(int)
    out["not_rising__no_rain_now_or_tomorrow"] = ((pt < 1) & (ptm < 1)).astype(int)
    out["not_rising__flat_large_river"] = ((d1.abs() <= 0.5) & (q > 1000)).astype(int)
    out["not_rising__recession_after_peak"] = ((d1 > 0) & (d3 < -20)).astype(int)
    out["not_rising__cold_late_season_dry"] = ((df["month"] >= 10) & (df["temp_max_c"] < 15) & (pt < 2) & (ptm < 2)).astype(int)
    return out
