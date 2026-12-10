import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    oz = df["ozone_max_today"]
    no2 = df["no2_mean_today"]
    tt = df["temp_max_today_c"]
    tm = df["temp_max_tomorrow_c"]
    sr = df["solar_radiation_tomorrow_mj_m2"]
    cc = df["cloud_cover_tomorrow_pct"]
    wd = df["wind_max_tomorrow_kmh"]
    hu = df["humidity_tomorrow_pct"]
    lat = df["abs_latitude"]
    mo = df["month"]

    # high-ozone evidence
    out["high__persist_high_ozone"] = (oz >= 110).astype(int)
    out["high__very_high_ozone"] = (oz >= 140).astype(int)
    out["high__hot_sunny"] = ((tm >= 30) & (sr >= 17)).astype(int)
    out["high__clear_sky_sunny"] = ((cc <= 35) & (sr >= 15)).astype(int)
    out["high__dry_hot"] = ((hu <= 55) & (tm >= 24)).astype(int)
    out["high__stagnant_high_oz"] = ((wd <= 13) & (oz >= 95)).astype(int)
    out["high__strong_sun_warming"] = ((sr >= 22) & (tm - tt >= 2)).astype(int)
    out["high__low_lat_warm"] = ((lat <= 35) & (tm >= 30) & (cc <= 65)).astype(int)

    # ok-ozone evidence
    out["ok__low_ozone_today"] = (oz < 75).astype(int)
    out["ok__cool_tomorrow"] = (tm < 18).astype(int)
    out["ok__low_solar"] = (sr < 12).astype(int)
    out["ok__cloudy_humid"] = ((cc >= 75) & (hu >= 75)).astype(int)
    out["ok__windy"] = (wd >= 20).astype(int)
    out["ok__high_lat_autumn"] = ((lat >= 45) & (mo >= 9)).astype(int)
    out["ok__cooling_trend"] = ((tt - tm) >= 3).astype(int)
    out["ok__titration_no2"] = ((no2 >= 40) & (oz < 100)).astype(int)
    return out
