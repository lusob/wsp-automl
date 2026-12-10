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
    mon = df["month"]
    tmax = df["temp_max_c"]

    # --- rising ---
    # Moderate positive momentum on a sizeable river tends to persist
    out["rising__moderate_1d_rise_large_river"] = ((d1 > 1) & (d1 < 30) & (q > 50)).astype(int)
    # Sustained rise over 3 days and still rising
    out["rising__sustained_rise"] = ((d1 > 0) & (d3 > 1) & (d3 < 200) & (q > 50)).astype(int)
    # Tropical monsoon season large rivers (Jul-Sep) rising
    out["rising__tropical_monsoon"] = ((lat < 25) & mon.isin([7, 8, 9]) & (q > 500) & (d1 > -5)).astype(int)
    # Heavy rain tomorrow on top of a wet week
    out["rising__heavy_rain_tomorrow"] = ((pt >= 10) & (p7 >= 15)).astype(int)
    # Recent heavy rainfall upstream signal
    out["rising__wet_3d_rain_today"] = ((p3 >= 5) & (p0 >= 2) & (d1 > 0) & (d1 < 50)).astype(int)
    # Recession has bottomed out: small 1d drop after big 3d drop, rain arriving
    out["rising__recession_end_rain"] = ((d1 > -10) & (d1 < 0) & (d3 < -20) & (pt >= 5)).astype(int)

    # --- not_rising ---
    # Flat or falling discharge
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    # Completely flat (regulated / steady flow)
    out["not_rising__flat"] = (d1.abs() < 0.1).astype(int)
    # Dry spell: no rain recently and none tomorrow
    out["not_rising__dry_spell"] = ((p7 < 3) & (pt < 1) & (d1 < 1)).astype(int)
    # Tiny flashy streams after a spike tend to recede
    out["not_rising__small_river_spike"] = ((q < 20) & (d1 > 30)).astype(int)
    # Very large 3d jump: flood peak passing
    out["not_rising__post_peak"] = ((d3 > 200) | (d1 > 100)).astype(int)
    # Late season (Oct-Nov) recession in mid/high latitudes
    out["not_rising__late_season_midlat"] = ((mon >= 10) & (lat > 30) & (d1 < 1)).astype(int)
    # Hot, dry conditions with no rain tomorrow
    out["not_rising__hot_dry"] = ((tmax > 35) & (p3 < 1) & (pt < 1) & (lat > 25)).astype(int)
    # Small river with no rain tomorrow
    out["not_rising__small_no_rain"] = ((q < 10) & (pt < 1) & (d1 < 5)).astype(int)

    return out
