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
    lat = df["abs_latitude"]

    # rough-sea evidence
    out["rough__already_rough_today"] = (wh >= 2.5).astype(int)
    out["rough__big_swell_long_period"] = ((sw >= 2.2) & (per >= 10)).astype(int)
    out["rough__strong_wind_tomorrow"] = (wn >= 38).astype(int)
    out["rough__growing_sea_with_wind"] = ((dh >= 0.25) & (wn >= 33) & (wh >= 1.8)).astype(int)
    out["rough__gale_gusts_tomorrow"] = ((gn >= 54) & (wn >= 35)).astype(int)
    out["rough__high_lat_autumn_storm"] = ((lat >= 50) & (df["month"] >= 10) & (wh >= 2.2)).astype(int)
    out["rough__falling_pressure_wind"] = ((dp <= -3) & (wn >= 30) & (wh >= 1.5)).astype(int)
    out["rough__large_wind_waves"] = ((ww >= 1.5) & (wh >= 2.3)).astype(int)

    # moderate-sea evidence
    out["moderate__small_sea_today"] = (wh < 1.6).astype(int)
    out["moderate__light_wind_tomorrow"] = (wn < 28).astype(int)
    out["moderate__weak_gusts_tomorrow"] = (gn < 40).astype(int)
    out["moderate__wind_easing_rising_pressure"] = ((wn < wt - 5) & (dp > 2)).astype(int)
    out["moderate__decaying_sea"] = ((dh < -0.2) & (wh < 2.5) & (wn < 35)).astype(int)
    out["moderate__low_wind_waves_low_swell"] = ((ww < 0.8) & (sw < 1.8)).astype(int)
    out["moderate__tropics_or_low_lat_calm"] = ((lat < 25) & (wn < 35)).astype(int)
    out["moderate__short_period_small"] = ((per < 8.5) & (wh < 2.0)).astype(int)

    return out
