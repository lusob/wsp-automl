import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    wh = df["wave_height_max_today_m"]
    sw = df["swell_height_max_today_m"]
    ww = df["wind_wave_height_max_today_m"]
    per = df["wave_period_max_today_s"]
    chg = df["wave_height_change_24h_m"]
    wt = df["wind_max_today_kmh"]
    wtm = df["wind_max_tomorrow_kmh"]
    gst = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]

    # rough rules
    out["rough__high_wave_today"] = (wh >= 2.8).astype(int)
    out["rough__big_swell"] = (sw >= 2.2).astype(int)
    out["rough__long_period_moderate_wave"] = ((per >= 10.0) & (wh >= 1.9)).astype(int)
    out["rough__strong_wind_tomorrow_with_sea"] = ((wtm >= 35) & (wh >= 2.0)).astype(int)
    out["rough__gale_tomorrow"] = ((wtm >= 48) & (wh >= 1.5)).astype(int)
    out["rough__large_wind_sea"] = ((ww >= 2.0) & (wt >= 45)).astype(int)
    out["rough__falling_pressure_high_sea"] = ((dp <= -2) & (wh >= 2.0)).astype(int)

    # moderate rules
    out["moderate__low_wave_today"] = (wh < 1.6).astype(int)
    out["moderate__small_swell"] = (sw < 1.5).astype(int)
    out["moderate__light_wind_tomorrow"] = ((wtm < 30) & (wh < 2.8)).astype(int)
    out["moderate__short_period"] = ((per < 9.0) & (wh < 2.4)).astype(int)
    out["moderate__rising_pressure"] = ((dp >= 3) & (wh < 2.6)).astype(int)
    out["moderate__weak_gusts"] = ((gst < 40) & (wh < 2.5)).astype(int)
    out["moderate__calm_today"] = ((wt < 25) & (wh < 2.0)).astype(int)
    return out
