import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = df["abs_latitude"]
    tmax = df["temp_max_c"]
    dtmax = df["temp_max_change_24h_c"]
    dp = df["pressure_change_24h_hpa"]
    precip = df["precip_today_mm"]
    cloud = df["cloud_cover_pct"]
    wind = df["wind_max_kmh"]
    hum = df["humidity_mean_pct"]
    solar = df["solar_radiation_mj_m2"]
    spread = df["temp_max_c"] - df["dew_point_c"]

    # --- cooler: evidence that tomorrow's max drops >= 2 C ---
    # Today warmed noticeably -> mean reversion / warm sector before a front
    out["cooler__warmed_today"] = (dtmax >= 1.5).astype(int)
    # Mid/high latitude, frontal belt
    out["cooler__midlat_warm_jump"] = ((lat >= 30) & (dtmax >= 1.0)).astype(int)
    # Falling pressure ahead of a front with warmth
    out["cooler__pressure_falling_warm"] = ((dp <= -2) & (dtmax >= 0)).astype(int)
    # Very hot day at extratropical latitude (heat episodes tend to break)
    out["cooler__hot_extratropics"] = ((lat >= 30) & (tmax >= 30)).astype(int)
    # Strong pressure rise at high latitude after warm day -> cold advection arriving
    out["cooler__highlat_pressure_rise_warm"] = ((lat >= 45) & (dp >= 4) & (dtmax >= 1)).astype(int)
    # Late-season mid/high latitude with sunny warm day (radiative + frontal cooling)
    out["cooler__autumn_highlat_warm"] = ((lat >= 40) & (df["month"] >= 9) & (dtmax >= 1)).astype(int)
    # Windy, falling pressure in mid latitudes
    out["cooler__windy_falling_midlat"] = ((lat >= 30) & (wind >= 20) & (dp < -1)).astype(int)

    # --- not: evidence that tomorrow is NOT >= 2 C cooler ---
    # Tropics: very stable day-to-day maxima
    out["not__tropics"] = (lat < 25).astype(int)
    # Already cooled sharply today (front already passed)
    out["not__already_cooled"] = (dtmax <= -2).astype(int)
    # Strong pressure rise after cooling -> post-frontal high building, rebound likely
    out["not__post_frontal_rise"] = ((dp >= 4) & (dtmax <= 0)).astype(int)
    # Overcast, wet, humid day: max already suppressed, little room to fall
    out["not__overcast_wet"] = ((cloud >= 85) & (precip >= 1)).astype(int)
    # Small temperature change and steady pressure -> persistence
    out["not__steady_state"] = ((dtmax.abs() < 1) & (dp.abs() < 2)).astype(int)
    # Saturated air / small dewpoint spread -> damped diurnal range
    out["not__humid_small_spread"] = ((hum >= 85) | (spread <= 4)).astype(int)
    # Low solar radiation day: max already low
    out["not__low_solar"] = (solar < 8).astype(int)
    # Cooling or flat today
    out["not__no_warmup"] = (dtmax <= 0).astype(int)

    return out
