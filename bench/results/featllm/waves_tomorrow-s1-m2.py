import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    wh = df["wave_height_max_today_m"]
    sw = df["swell_height_max_today_m"]
    ww = df["wind_wave_height_max_today_m"]
    per = df["wave_period_max_today_s"]
    dwh = df["wave_height_change_24h_m"]
    wt = df["wind_max_today_kmh"]
    wtm = df["wind_max_tomorrow_kmh"]
    gtm = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]

    # rough evidence
    out["rough__big_waves_today"] = (wh >= 3.0).fillna(False).astype(int)
    out["rough__big_swell_today"] = (sw >= 2.5).fillna(False).astype(int)
    out["rough__near_thresh_long_period"] = ((wh >= 2.3) & (per >= 11.0)).fillna(False).astype(int)
    out["rough__building_seas"] = ((wh >= 2.0) & (dwh >= 0.3)).fillna(False).astype(int)
    out["rough__strong_wind_tomorrow"] = ((wtm >= 40) | (gtm >= 55)).fillna(False).astype(int)
    out["rough__falling_pressure_windy"] = ((dp <= -3) & (wtm >= 35)).fillna(False).astype(int)
    out["rough__large_wind_waves"] = (ww >= 1.7).fillna(False).astype(int)

    # moderate evidence
    out["moderate__small_waves_today"] = (wh < 1.5).fillna(False).astype(int)
    out["moderate__below_thresh_today"] = (wh < 2.2).fillna(False).astype(int)
    out["moderate__light_wind_tomorrow"] = ((wtm < 30) & (gtm < 40)).fillna(False).astype(int)
    out["moderate__decaying_seas"] = ((dwh < 0) & (wh < 2.5)).fillna(False).astype(int)
    out["moderate__short_period"] = (per < 8.0).fillna(False).astype(int)
    out["moderate__small_swell"] = (sw < 1.6).fillna(False).astype(int)
    out["moderate__weakening_wind"] = ((wtm < wt - 5) & (wh < 3.0)).fillna(False).astype(int)
    return out
