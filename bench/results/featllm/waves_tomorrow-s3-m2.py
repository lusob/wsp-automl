import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    wh = df["wave_height_max_today_m"]
    sw = df["swell_height_max_today_m"]
    ww = df["wind_wave_height_max_today_m"]
    per = df["wave_period_max_today_s"]
    dh = df["wave_height_change_24h_m"]
    w0 = df["wind_max_today_kmh"]
    w1 = df["wind_max_tomorrow_kmh"]
    g1 = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]

    # Evidence for rough
    out["rough__already_rough_today"] = (wh >= 2.5).astype(int)
    out["rough__high_and_building"] = ((wh >= 2.2) & (dh > 0)).astype(int)
    out["rough__big_long_swell"] = ((sw >= 2.4) & (per >= 12)).astype(int)
    out["rough__strong_wind_tomorrow_with_seas"] = ((w1 >= 40) & (wh >= 2.0)).astype(int)
    out["rough__high_wind_sea"] = ((ww >= 1.5) & (wh >= 2.0)).astype(int)
    out["rough__falling_pressure_storm"] = ((dp <= -3) & (g1 >= 45) & (wh >= 1.8)).astype(int)
    out["rough__gale_gusts_tomorrow"] = ((g1 >= 60) & (wh >= 2.0)).astype(int)

    # Evidence for moderate
    out["moderate__low_waves_today"] = (wh < 1.8).astype(int)
    out["moderate__small_swell"] = (sw < 1.5).astype(int)
    out["moderate__weak_wind_tomorrow"] = ((w1 < 30) & (wh < 2.5)).astype(int)
    out["moderate__light_gusts_tomorrow"] = (g1 < 40).astype(int)
    out["moderate__decaying_sea"] = ((dh <= -0.4) & (wh < 2.6)).astype(int)
    out["moderate__wind_easing"] = ((w1 < w0 - 8) & (wh < 2.5)).astype(int)
    out["moderate__rising_pressure_calm"] = ((dp >= 2) & (wh < 2.2)).astype(int)
    return out
