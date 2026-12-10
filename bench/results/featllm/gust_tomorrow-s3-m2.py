import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    lat = df["abs_latitude"]
    gust = df["gusts_max_today_kmh"]
    wmax = df["wind_max_kmh"]
    dp = df["pressure_change_24h_hpa"]
    p = df["pressure_msl_hpa"]
    dew = df["dew_point_c"]
    tmax = df["temp_max_c"]
    hum = df["humidity_mean_pct"]
    month = df["month"]

    # ---------------- windy evidence ----------------
    # Strong gusts today tend to persist into tomorrow
    out["windy__gusts_today_strong"] = (gust >= 36).astype(int)
    # High sustained wind today
    out["windy__wind_max_high"] = (wmax >= 17).astype(int)
    # Mid-latitude storm-track / subtropical-ridge-edge belt
    out["windy__midlat_belt"] = ((lat >= 30) & (lat <= 60)).astype(int)
    # Large 24h pressure tendency signals passing fronts / tight gradients
    out["windy__pressure_tendency_large"] = (dp.abs() >= 2.5).astype(int)
    # Strong anticyclone ridging (tight gradient on its flank)
    out["windy__high_pressure"] = (p >= 1021).astype(int)
    # Cool, drier air mass at subtropical/mid latitudes (post-frontal)
    out["windy__cool_dry_airmass"] = ((dew <= 13) & (lat >= 23) & (tmax <= 25)).astype(int)
    # Subtropical spring (Oct-Nov) in the ~23-35° band: active frontal season
    out["windy__subtropical_spring"] = (
        (lat >= 23) & (lat <= 36) & (month >= 10)
    ).astype(int)

    # ---------------- calm evidence ----------------
    # Deep tropics: weak pressure gradients
    out["calm__tropical"] = (lat < 15).astype(int)
    # Weak gusts today
    out["calm__gusts_today_weak"] = (gust < 30).astype(int)
    # Light sustained wind
    out["calm__wind_max_light"] = (wmax < 11).astype(int)
    # Very humid, warm air mass (tropical/monsoon regime)
    out["calm__warm_humid"] = ((dew >= 20) & (hum >= 70)).astype(int)
    # Steady pressure: no frontal system approaching
    out["calm__pressure_steady"] = (dp.abs() < 1.0).astype(int)
    # Hot day (summer heat, weak gradient)
    out["calm__hot_day"] = (tmax >= 30).astype(int)
    # Low/average pressure with little change (summer thermal regime)
    out["calm__low_pressure_quiet"] = ((p <= 1013) & (dp.abs() < 1.5)).astype(int)

    return out
