import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    mag = df["magnitude"]
    dep = df["depth_km"]
    lat = df["latitude"]
    lon = df["longitude"]
    nst = df["n_stations"]
    gap = df["azimuthal_gap_deg"]
    dmin = df["nearest_station_deg"]

    # Regions
    aleutians = (lat > 50) & (lat < 66) & ((lon < -145) | (lon > 165))
    california = (lat > 32) & (lat < 42) & (lon > -125) & (lon < -114)
    conus = (lat > 24) & (lat < 50) & (lon > -125) & (lon < -66)
    japan = (lat > 30) & (lat < 46) & (lon > 128) & (lon < 146)
    remote_pacific = ((lon > 160) | (lon < -150)) & (lat < 20) & (lat > -50)
    populated_se_asia = (lat > -10) & (lat < 20) & (lon > 95) & (lon < 130)

    # FELT rules
    out["felt__large_mag"] = (mag >= 5.5).astype(int)
    out["felt__shallow_m5"] = ((mag >= 4.8) & (dep < 80) & (dmin < 2.0)).astype(int)
    out["felt__dense_network"] = ((nst >= 100) & (gap < 100) & (dep < 100)).astype(int)
    out["felt__us_mainland"] = (conus & (mag >= 2.5)).astype(int)
    out["felt__california_close_station"] = (california & (dmin < 0.3)).astype(int)
    out["felt__japan_moderate"] = (japan & (mag >= 4.3) & (dep < 100)).astype(int)
    out["felt__seasia_shallow_m49"] = (populated_se_asia & (mag >= 4.9) & (dep < 100)).astype(int)

    # NOT_FELT rules
    out["not_felt__small_mag_outside_conus"] = ((mag < 3.5) & ~conus).astype(int)
    out["not_felt__aleutians_small"] = (aleutians & (mag < 4.5)).astype(int)
    out["not_felt__very_deep"] = (dep >= 250).astype(int)
    out["not_felt__large_gap"] = (gap >= 200).astype(int)
    out["not_felt__far_station"] = (dmin >= 4.0).astype(int)
    out["not_felt__remote_pacific"] = (remote_pacific & (mag < 5.5)).astype(int)
    out["not_felt__few_stations_moderate"] = ((nst < 40) & (mag < 4.8)).astype(int)
    out["not_felt__mid_mag_default_depth"] = ((mag < 5.0) & (dep == 10) & ~conus & ~japan).astype(int)

    return out
