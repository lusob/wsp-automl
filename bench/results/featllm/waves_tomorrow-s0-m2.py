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
    wn = df["wind_max_tomorrow_kmh"]
    gn = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]
    lat = df["abs_latitude"]
    mon = df["month"]

    # ---- rough ----
    out["rough__already_high_waves"] = (wh >= 2.75).astype(int)
    out["rough__big_swell"] = (sw >= 2.5).astype(int)
    out["rough__strong_wind_tomorrow"] = (wn >= 48).astype(int)
    out["rough__strong_gusts_tomorrow"] = (gn >= 65).astype(int)
    out["rough__long_period_swell_building"] = ((per >= 11.5) & (wh >= 2.3)).astype(int)
    out["rough__near_threshold_rising_wind"] = ((wh >= 2.0) & (wn > wt + 8)).astype(int)
    out["rough__high_and_growing"] = ((wh >= 2.3) & (dwh > 0.3)).astype(int)
    out["rough__autumn_midlat_swell"] = ((mon >= 10) & (lat >= 30) & (sw >= 2.0)).astype(int)

    # ---- moderate ----
    out["moderate__low_waves"] = (wh < 2.0).astype(int)
    out["moderate__small_swell"] = (sw < 1.6).astype(int)
    out["moderate__light_wind_tomorrow"] = (wn < 35).astype(int)
    out["moderate__weak_gusts_tomorrow"] = (gn < 45).astype(int)
    out["moderate__wind_easing"] = ((wn < wt - 5) & (sw < 2.5)).astype(int)
    out["moderate__summer_month"] = ((mon <= 8) & (wh < 2.5)).astype(int)
    out["moderate__small_wind_sea_short_period"] = ((ww < 0.6) & (wh < 2.2)).astype(int)
    out["moderate__falling_waves"] = ((dwh < -0.3) & (wh < 2.4)).astype(int)
    return out
