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
    wm = df["wind_max_tomorrow_kmh"]
    gm = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]
    lat = df["abs_latitude"]

    # --- rough rules ---
    out["rough__already_high"] = (wh >= 2.5).astype(int)
    out["rough__near_thresh_rising"] = ((wh >= 2.2) & (dh > 0.2)).astype(int)
    out["rough__big_swell"] = (sw >= 2.5).astype(int)
    out["rough__windsea_strong_wind"] = ((ww >= 1.5) & (wm >= 27)).astype(int)
    out["rough__strong_wind_tomorrow"] = ((wm >= 45) & (wh >= 1.8)).astype(int)
    out["rough__falling_pressure_sea"] = ((dp <= -3) & (wh >= 2.0)).astype(int)
    out["rough__high_lat_gale"] = ((lat >= 50) & (gm >= 50) & (wh >= 2.0)).astype(int)

    # --- moderate rules ---
    out["moderate__low_wave"] = (wh < 1.8).astype(int)
    out["moderate__falling_waves"] = ((dh <= -0.5) & (wh < 2.6)).astype(int)
    out["moderate__light_wind_tomorrow"] = ((wm < 28) & (wh < 2.5)).astype(int)
    out["moderate__weak_gusts"] = (gm < 37).astype(int)
    out["moderate__small_windsea"] = ((ww < 0.6) & (wh < 2.2)).astype(int)
    out["moderate__rising_pressure"] = ((dp >= 2) & (wh < 2.5)).astype(int)
    out["moderate__wind_dropping"] = ((wm < wt - 10) & (wh < 2.4)).astype(int)

    return out
