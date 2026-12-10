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
    wn = df["wind_max_tomorrow_kmh"]
    gn = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]

    # rough evidence
    out["rough__high_waves_today"] = (wh >= 2.75).astype(int)
    out["rough__big_long_swell"] = ((sw >= 2.4) & (per >= 11)).astype(int)
    out["rough__strong_wind_tomorrow"] = (wn >= 45).astype(int)
    out["rough__strong_gusts_tomorrow"] = (gn >= 66).astype(int)
    out["rough__near_threshold_wind_up"] = ((wh >= 2.2) & (wn >= wt) & (wn >= 30)).astype(int)
    out["rough__high_wind_sea"] = (ww >= 2.5).astype(int)
    out["rough__growing_sea_windy"] = ((wh >= 2.0) & (dch >= 0.3) & (wn >= 35)).astype(int)

    # moderate evidence
    out["moderate__low_waves_today"] = (wh < 1.6).astype(int)
    out["moderate__below_2m_calm_tomorrow"] = ((wh < 2.0) & (wn < 40)).astype(int)
    out["moderate__weak_wind_tomorrow"] = (wn < 26).astype(int)
    out["moderate__weak_gusts_tomorrow"] = (gn < 40).astype(int)
    out["moderate__small_swell"] = (sw < 1.6).astype(int)
    out["moderate__wind_easing"] = ((wn < wt - 5) & (wh < 2.7)).astype(int)
    out["moderate__short_period_small"] = ((per < 9) & (wh < 2.5)).astype(int)
    return out
