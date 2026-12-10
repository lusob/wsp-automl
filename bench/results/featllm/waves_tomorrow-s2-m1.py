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
    mon = df["month"]

    # rough evidence
    out["rough__high_wave_today"] = (wh >= 2.8).astype(int)
    out["rough__big_long_swell"] = ((sw >= 2.0) & (per >= 9.0)).astype(int)
    out["rough__strong_wind_tomorrow_highish_sea"] = ((wtm >= 40) & (wh >= 2.0)).astype(int)
    out["rough__large_wind_sea"] = (ww >= 2.0).astype(int)
    out["rough__long_period_swell_near_threshold"] = ((wh >= 1.9) & (per >= 11.0)).astype(int)
    out["rough__late_season_heavy_sea"] = ((mon >= 10) & (wh >= 2.2) & (per >= 9.5)).astype(int)
    out["rough__strong_gusts_and_seas"] = ((gst >= 60) & (wh >= 1.8)).astype(int)

    # moderate evidence
    out["moderate__low_wave_today"] = (wh < 1.6).astype(int)
    out["moderate__weak_wind_tomorrow"] = ((wtm < 30) & (wh < 2.4)).astype(int)
    out["moderate__small_swell"] = (sw < 1.4).astype(int)
    out["moderate__short_period"] = (per < 8.0).astype(int)
    out["moderate__light_gusts"] = (gst < 40).astype(int)
    out["moderate__rising_pressure_moderate_sea"] = ((dp >= 3) & (wh < 2.5)).astype(int)
    out["moderate__calm_today"] = ((wt < 25) & (wh < 2.0)).astype(int)
    return out
