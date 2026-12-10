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

    # rough evidence
    out["rough__high_wave_today"] = (wh >= 2.5).astype(int)
    out["rough__big_swell_today"] = (sw >= 2.2).astype(int)
    out["rough__strong_wind_tomorrow"] = (wn >= 40).astype(int)
    out["rough__strong_gusts_tomorrow"] = ((gn >= 55) & (wn >= 35)).astype(int)
    out["rough__building_sea"] = ((dwh >= 0.3) & (wh >= 1.8)).astype(int)
    out["rough__wind_rising_waves_mid"] = ((wn > wt) & (wn >= 35) & (wh >= 1.5)).astype(int)
    out["rough__falling_pressure_wind"] = ((dp <= -3) & (wn >= 30)).astype(int)
    out["rough__high_lat_wind_sea"] = ((lat >= 45) & (ww >= 1.0) & (wn >= 30)).astype(int)

    # moderate evidence
    out["moderate__low_wave_today"] = (wh < 1.6).astype(int)
    out["moderate__weak_wind_tomorrow"] = (wn < 27).astype(int)
    out["moderate__small_wind_sea"] = (ww < 0.5).astype(int)
    out["moderate__weak_gusts_tomorrow"] = (gn < 40).astype(int)
    out["moderate__decaying_sea"] = ((dwh < -0.1) & (wn < wt)).astype(int)
    out["moderate__rising_pressure"] = (dp >= 2).astype(int)
    out["moderate__tropics_low_wave"] = ((lat < 25) & (wh < 2.4)).astype(int)
    out["moderate__short_period_small"] = ((per < 8) & (wh < 2.0)).astype(int)

    return out
