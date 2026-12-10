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

    # rough rules
    out["rough__high_wave_today"] = (wh >= 2.6).astype(int)
    out["rough__near_threshold_rising"] = ((wh >= 2.3) & (dwh >= -0.1)).astype(int)
    out["rough__big_swell"] = (sw >= 2.5).astype(int)
    out["rough__strong_wind_tomorrow"] = ((wtm >= 40) & (wh >= 2.0)).astype(int)
    out["rough__high_gusts_with_sea"] = ((gtm >= 50) & (wh >= 2.3)).astype(int)
    out["rough__large_wind_sea"] = (ww >= 1.6).astype(int)
    out["rough__pressure_drop_windy"] = ((dp <= -3) & (wt >= 30) & (wh >= 2.0)).astype(int)

    # moderate rules
    out["moderate__low_wave_today"] = (wh < 1.8).astype(int)
    out["moderate__below_thresh_falling"] = ((wh < 2.3) & (dwh <= 0)).astype(int)
    out["moderate__light_wind_tomorrow"] = ((wtm < 30) & (wh < 2.4)).astype(int)
    out["moderate__weak_gusts"] = (gtm < 40).astype(int)
    out["moderate__small_wind_sea"] = ((ww < 0.6) & (wh < 2.5)).astype(int)
    out["moderate__pressure_rising"] = ((dp >= 2) & (wh < 2.4)).astype(int)
    out["moderate__wave_decaying_fast"] = (dwh <= -0.6).astype(int)

    return out
