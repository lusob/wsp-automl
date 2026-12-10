import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    wh = df["wave_height_max_today_m"]
    sw = df["swell_height_max_today_m"]
    ww = df["wind_wave_height_max_today_m"]
    per = df["wave_period_max_today_s"]
    dch = df["wave_height_change_24h_m"]
    wt = df["wind_max_today_kmh"]
    wtm = df["wind_max_tomorrow_kmh"]
    gst = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]
    month = df["month"]

    # rough evidence
    out["rough__high_wave_today"] = (wh >= 3.3).astype(int)
    out["rough__big_long_swell"] = ((sw >= 2.4) & (per >= 11)).astype(int)
    out["rough__near_threshold_rising"] = ((wh >= 2.0) & (dch >= 0.3) & (wtm >= 30)).astype(int)
    out["rough__strong_wind_tomorrow"] = ((wtm >= 40) & (wh >= 2.0)).astype(int)
    out["rough__severe_gusts"] = (gst >= 60).astype(int)
    out["rough__late_season_energetic"] = ((month >= 10) & (wh >= 2.3) & (per >= 10)).astype(int)
    out["rough__long_period_swell_near"] = ((wh >= 2.3) & (per >= 11.5)).astype(int)

    # moderate evidence
    out["moderate__low_wave_today"] = (wh < 1.5).astype(int)
    out["moderate__small_swell"] = (sw < 1.5).astype(int)
    out["moderate__light_wind_tomorrow"] = ((wtm < 25) & (wh < 2.3)).astype(int)
    out["moderate__falling_waves"] = ((dch <= -0.2) & (wh < 2.5) & (wtm < 35)).astype(int)
    out["moderate__short_period"] = ((per < 8) & (wh < 2.5)).astype(int)
    out["moderate__summer_calm"] = ((month <= 8) & (wh < 2.0) & (wtm < 35)).astype(int)
    out["moderate__weak_gusts"] = (gst < 35).astype(int)
    return out
