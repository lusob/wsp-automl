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
    month = df["month"]

    # rough evidence
    out["rough__big_waves_today"] = (wh >= 2.8).astype(int)
    out["rough__big_swell_today"] = (sw >= 2.2).astype(int)
    out["rough__long_period_high_swell"] = ((per >= 10.5) & (sw >= 1.5)).astype(int)
    out["rough__strong_wind_tomorrow_and_waves"] = ((wn >= 35) & (wh >= 2.0)).astype(int)
    out["rough__gale_gusts_tomorrow"] = ((gn >= 60) & (wh >= 1.8)).astype(int)
    out["rough__strong_wind_sea_today"] = ((wt >= 45) & (ww >= 2.0)).astype(int)
    out["rough__autumn_swell"] = ((month >= 10) & (sw >= 1.5) & (per >= 10)).astype(int)
    out["rough__falling_pressure_high_sea"] = ((dp <= -2) & (wh >= 2.2)).astype(int)

    # moderate evidence
    out["moderate__small_waves_today"] = (wh < 1.5).astype(int)
    out["moderate__small_swell"] = (sw < 1.2).astype(int)
    out["moderate__short_period"] = (per < 8).astype(int)
    out["moderate__light_wind_tomorrow"] = (wn < 25).astype(int)
    out["moderate__low_gusts_tomorrow"] = (gn < 40).astype(int)
    out["moderate__rising_pressure"] = (dp >= 3).astype(int)
    out["moderate__weak_wind_today_small_sea"] = ((wt < 25) & (wh < 2.0)).astype(int)
    out["moderate__mid_waves_moderate_wind"] = ((wh < 2.4) & (wn < 35) & (per < 10.5)).astype(int)

    return out
