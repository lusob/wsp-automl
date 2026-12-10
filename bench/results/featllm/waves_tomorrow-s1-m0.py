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
    gt = df["gusts_max_tomorrow_kmh"]
    dp = df["pressure_change_24h_hpa"]
    mon = df["month"]

    # rough evidence
    out["rough__high_wave_today"] = (wh >= 3.0).astype(int)
    out["rough__big_long_swell"] = ((sw >= 2.4) & (per >= 11)).astype(int)
    out["rough__near_threshold_strong_wind_tmrw"] = ((wh >= 2.0) & (wtm >= 40)).astype(int)
    out["rough__strong_gusts_tmrw"] = ((gt >= 55) & (wh >= 1.8)).astype(int)
    out["rough__building_sea"] = ((chg >= 0.3) & (wh >= 2.0)).astype(int)
    out["rough__long_period_moderate_height"] = ((per >= 11.5) & (wh >= 2.3)).astype(int)
    out["rough__late_season_big_sea"] = ((mon >= 10) & (wh >= 2.4)).astype(int)
    out["rough__falling_pressure_windy"] = ((dp <= -3) & (wtm >= 40)).astype(int)

    # moderate evidence
    out["moderate__low_wave_today"] = (wh < 1.5).astype(int)
    out["moderate__small_swell"] = (sw < 1.3).astype(int)
    out["moderate__light_wind_tmrw"] = (wtm < 25).astype(int)
    out["moderate__short_period_small"] = ((per < 8) & (wh < 2.2)).astype(int)
    out["moderate__decaying_sea"] = ((chg < -0.1) & (wh < 2.5) & (wtm < 35)).astype(int)
    out["moderate__weak_gusts_tmrw"] = (gt < 35).astype(int)
    out["moderate__below_threshold_calm_wind"] = ((wh < 2.2) & (wtm < 35)).astype(int)
    out["moderate__summer_small"] = ((mon <= 8) & (wh < 2.0)).astype(int)

    return out
