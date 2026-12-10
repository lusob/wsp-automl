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
    tmax = df["temp_max_c"]

    # --- rising evidence ---
    # Rising limb just started: up today but not yet a big 3-day surge (fresh momentum)
    out["rising__fresh_rise"] = ((d1 > 3) & (d3 < 50)).astype(int)
    # Heavy rain today on a not-huge river -> response tomorrow
    out["rising__heavy_rain_today"] = ((p0 >= 10) & (q < 5000)).astype(int)
    # Significant rain forecast tomorrow plus wet recent days
    out["rising__rain_tomorrow_wet"] = ((pt >= 3) & (p3 >= 1)).astype(int)
    # Wet antecedent week with ongoing rain and discharge not already falling hard
    out["rising__wet_week_not_receding"] = ((p7 >= 20) & (p0 >= 0.3) & (d1 > -5)).astype(int)
    # Flat/stable river and new rain arriving tomorrow
    out["rising__flat_then_rain"] = ((d1.abs() < 1) & (pt >= 2)).astype(int)
    # Cool-season storm on small river (rain-driven quick response)
    out["rising__cool_storm_small"] = ((tmax < 20) & (p3 >= 15) & (q < 500)).astype(int)

    # --- not_rising evidence ---
    # No rain recently or tomorrow
    out["not_rising__dry"] = ((p3 < 1) & (pt < 1)).astype(int)
    # Already receding
    out["not_rising__receding"] = ((d1 < -3) & (pt < 5)).astype(int)
    # Large river with tiny day-to-day changes (sluggish, rarely >1%/day)
    out["not_rising__large_stable"] = ((q > 1500) & (d1.abs() < 2)).astype(int)
    # Hot, dry conditions (evaporation, no rain input)
    out["not_rising__hot_dry"] = ((tmax > 33) & (p0 < 1) & (pt < 1)).astype(int)
    # Big multi-day surge already happened -> peak likely passing
    out["not_rising__post_peak"] = ((d3 > 30) & (d1 < 15)).astype(int)
    # Rain was in the past week but none now and none tomorrow
    out["not_rising__rain_ended"] = ((p7 >= 10) & (p0 < 0.5) & (pt < 0.5)).astype(int)
    # Very wet recent period already reflected in discharge, rain easing tomorrow
    out["not_rising__saturated_easing"] = ((p3 >= 40) & (pt < p0) & (d1 < 20)).astype(int)

    return out.fillna(0).astype(int)
