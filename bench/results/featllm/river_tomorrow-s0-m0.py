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
    m = df["month"]
    tmax = df["temp_max_c"]

    # ---- rising ----
    # Large river already rising moderately: momentum in big basins persists
    out["rising__large_river_rising_1d"] = ((q > 300) & (d1 > 1) & (d1 < 30)).astype(int)
    # Sustained multi-day rise on a sizable river
    out["rising__sustained_3d_rise"] = ((q > 50) & (d1 > 0) & (d3 > 2)).astype(int)
    # Tropical monsoon-season large river (Jul-Sep flood build-up)
    out["rising__tropical_monsoon_big_river"] = ((lat < 25) & (m >= 7) & (m <= 9) & (q > 1000) & (d1 > -3)).astype(int)
    # Substantial rain forecast tomorrow after wet week
    out["rising__rain_tomorrow_wet_week"] = ((pt >= 8) & (p7 >= 15)).astype(int)
    # Heavy rain today/last 3 days on a river not yet responding much
    out["rising__heavy_recent_rain_lagged"] = ((p3 >= 20) & (d1 > -2) & (d1 < 20) & (q > 100)).astype(int)
    # Mid-size river with strong positive 1-day momentum (not a flashy tiny stream)
    out["rising__midsize_strong_momentum"] = ((q > 30) & (d1 > 4) & (d3 > 0)).astype(int)

    # ---- not_rising ----
    # Falling over 1 day
    out["not_rising__falling_1d"] = (d1 < -1).astype(int)
    # Falling over 3 days
    out["not_rising__falling_3d"] = (d3 < -5).astype(int)
    # Tiny flashy stream after a spike: spikes recede quickly
    out["not_rising__tiny_stream_spike"] = ((q < 20) & (d1 > 10)).astype(int)
    # Very large jump already happened (peak likely reached)
    out["not_rising__post_spike_peak"] = ((d1 > 50) | (d3 > 150)).astype(int)
    # Dry conditions: no rain recently or forecast
    out["not_rising__dry_spell"] = ((p7 < 3) & (pt < 1) & (d1 <= 1)).astype(int)
    # Flat discharge (unchanged) with no notable rain forecast
    out["not_rising__flat_no_rain"] = ((d1.abs() < 0.5) & (pt < 5)).astype(int)
    # Late-season high latitude: recession period
    out["not_rising__autumn_highlat_recession"] = ((lat > 40) & (m >= 10) & (d1 <= 1)).astype(int)
    # Very small discharge rivers generally decline/no 1% rises without heavy rain
    out["not_rising__small_q_little_rain"] = ((q < 10) & (pt < 5) & (d1 <= 1)).astype(int)

    return out
