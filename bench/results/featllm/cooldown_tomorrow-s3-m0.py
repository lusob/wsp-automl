import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    dp = df["pressure_change_24h_hpa"]
    dtmax = df["temp_max_change_24h_c"]
    precip = df["precip_today_mm"]
    cloud = df["cloud_cover_pct"]
    hum = df["humidity_mean_pct"]
    month = df["month"]
    p = df["pressure_msl_hpa"]
    wind = df["wind_max_kmh"]

    # ---- cooler ----
    # Falling pressure at mid/high latitude: approaching front/trough
    out["cooler__falling_pressure_midlat"] = ((dp <= -2.5) & (lat >= 30)).astype(int)
    # Warm day at high latitude: likely to revert (anomalous heat before front)
    out["cooler__warm_highlat"] = ((lat >= 45) & (tmax >= 25)).astype(int)
    # Rain with falling pressure (frontal passage in progress)
    out["cooler__rain_falling_pressure"] = ((precip >= 5) & (dp < -1)).astype(int)
    # Autumn at high latitude: seasonal cooling, synoptic variability
    out["cooler__autumn_highlat"] = ((month >= 10) & (lat >= 45)).astype(int)
    # Big warm-up today at mid latitude tends to reverse
    out["cooler__big_warmup_midlat"] = ((dtmax >= 3) & (lat >= 30) & (dp <= 0)).astype(int)
    # Hot day with heavy cloud building (pre-frontal / convective breakdown)
    out["cooler__hot_cloudy_midlat"] = ((tmax >= 30) & (cloud >= 80) & (lat >= 25) & (dp <= 0)).astype(int)
    # Warm subtropical day with rain in late season
    out["cooler__subtrop_rain_late"] = ((lat >= 20) & (lat < 30) & (month >= 10) & (precip >= 5) & (tmax >= 25)).astype(int)

    # ---- not ----
    # Tropics: very stable day-to-day maxima
    out["not__tropics"] = (lat < 23).astype(int)
    # Rising pressure: post-frontal, cooling already happened
    out["not__rising_pressure"] = (dp >= 2).astype(int)
    # Already cooled sharply today
    out["not__already_cooled"] = (dtmax <= -2).astype(int)
    # Cool day already: little room to drop further
    out["not__cool_day"] = ((tmax < 20) & (lat < 45)).astype(int)
    # Stable pressure, small change in max temp
    out["not__stable"] = ((dp.abs() < 1.5) & (dtmax.abs() < 2)).astype(int)
    # Dry, sunny, high-pressure regime (desert/subtropical high)
    out["not__dry_high"] = ((hum < 55) & (cloud < 30) & (lat < 45)).astype(int)
    # Very humid monsoon-type regime with weak pressure gradient
    out["not__monsoon"] = ((hum >= 85) & (dew_hi := (df["dew_point_c"] >= 22)) & (lat < 30)).astype(int)

    return out
