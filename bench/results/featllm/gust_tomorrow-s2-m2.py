import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    g = df["gusts_max_today_kmh"]
    w = df["wind_max_kmh"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]

    # windy evidence: persistence of strong wind, deep lows, falling pressure
    out["windy__gusts_today_ge_42"] = (g >= 42).astype(int)
    out["windy__wind_max_ge_16"] = (w >= 16).astype(int)
    out["windy__low_pressure"] = (p <= 1005).astype(int)
    out["windy__gusts_35_and_falling_p"] = ((g >= 35) & (dp < 0)).astype(int)
    out["windy__tropical_trade_gusty"] = ((df["abs_latitude"] <= 15) & (g >= 35)).astype(int)
    out["windy__heavy_rain_storm"] = ((df["precip_today_mm"] >= 30) & (p <= 1008)).astype(int)
    out["windy__hot_dry_gusty"] = ((df["temp_max_c"] >= 33) & (df["humidity_mean_pct"] <= 50) & (g >= 38)).astype(int)

    # calm evidence: weak winds, high pressure, rising pressure, stable conditions
    out["calm__gusts_today_lt_30"] = (g < 30).astype(int)
    out["calm__wind_max_lt_10"] = (w < 10).astype(int)
    out["calm__high_pressure"] = (p >= 1022).astype(int)
    out["calm__strong_pressure_rise"] = (dp >= 2.5).astype(int)
    out["calm__clear_light_wind"] = ((df["cloud_cover_pct"] <= 25) & (w < 13)).astype(int)
    out["calm__cool_dry_highlat"] = ((df["abs_latitude"] >= 35) & (g < 35)).astype(int)
    out["calm__low_solar_light_wind"] = ((df["solar_radiation_mj_m2"] < 12) & (w < 12)).astype(int)
    return out
