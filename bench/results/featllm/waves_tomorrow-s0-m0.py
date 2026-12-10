import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    wh = df["wave_height_max_today_m"]
    sw = df["swell_height_max_today_m"]
    ww = df["wind_wave_height_max_today_m"]
    per = df["wave_period_max_today_s"]
    dh = df["wave_height_change_24h_m"]
    wt = df["wind_max_today_kmh"]
    wn = df["wind_max_tomorrow_kmh"]
    gn = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]

    # rough evidence
    out["rough__high_wave_today"] = (wh >= 2.8).astype(int)
    out["rough__big_swell"] = (sw >= 2.5).astype(int)
    out["rough__strong_wind_tomorrow"] = (wn >= 45).astype(int)
    out["rough__strong_gusts_tomorrow"] = (gn >= 66).astype(int)
    out["rough__growing_sea_near_threshold"] = ((wh >= 1.8) & (dh >= 0.4) & (wn >= 35)).astype(int)
    out["rough__long_period_swell_large"] = ((per >= 11.5) & (sw >= 2.0) & (wh >= 2.0)).astype(int)
    out["rough__wind_sea_strong"] = ((ww >= 2.0) & (wt >= 45)).astype(int)

    # moderate evidence
    out["moderate__low_wave_today"] = (wh < 1.6).astype(int)
    out["moderate__small_swell"] = (sw < 1.6).astype(int)
    out["moderate__light_wind_tomorrow"] = (wn < 30).astype(int)
    out["moderate__weak_gusts_tomorrow"] = (gn < 45).astype(int)
    out["moderate__below_thresh_no_wind"] = ((wh < 2.5) & (wn < 40)).astype(int)
    out["moderate__falling_seas"] = ((dh < -0.3) & (wh < 2.2) & (wn < 40)).astype(int)
    out["moderate__short_period_small"] = ((per < 9.5) & (wh < 2.4) & (wn < 45)).astype(int)

    return out
