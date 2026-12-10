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

    # Rough-sea evidence
    out["rough__high_wave_today"] = (wh >= 2.5).astype(int)
    out["rough__big_swell"] = (sw >= 2.2).astype(int)
    out["rough__strong_wind_tomorrow"] = (wn >= 38).astype(int)
    out["rough__strong_gusts_tomorrow"] = ((gn >= 50) & (wh >= 1.5)).astype(int)
    out["rough__building_sea"] = ((dwh >= 0.3) & (wh >= 1.8)).astype(int)
    out["rough__pressure_drop_windy"] = ((dp <= -3) & (wn >= 30)).astype(int)
    out["rough__wind_sea_active"] = ((ww >= 1.2) & (wt >= 35)).astype(int)
    out["rough__autumn_midlat_storm"] = ((lat >= 35) & (mon >= 10) & (wh >= 2.2)).astype(int)

    # Moderate-sea evidence
    out["moderate__low_wave_today"] = (wh < 1.6).astype(int)
    out["moderate__light_wind_tomorrow"] = (wn < 27).astype(int)
    out["moderate__small_swell"] = (sw < 1.3).astype(int)
    out["moderate__calm_wind_sea"] = (ww < 0.5).astype(int)
    out["moderate__decaying_sea"] = ((dwh < -0.2) & (wn < wt)).astype(int)
    out["moderate__pressure_rising"] = (dp >= 2).astype(int)
    out["moderate__tropics_low_wind"] = ((lat < 25) & (wn < 35)).astype(int)
    out["moderate__wind_dropping"] = ((wt - wn) >= 10).astype(int)
    return out
