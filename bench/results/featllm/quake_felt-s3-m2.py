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

    # Populated / dense-network regions
    calif = lat.between(32, 42) & lon.between(-125, -114)
    japan = lat.between(30, 46) & lon.between(128, 146)
    conus = lat.between(25, 49) & lon.between(-125, -66)
    philippines_indo = lat.between(-11, 20) & lon.between(95, 130)
    aleutians = lat.between(50, 58) & ((lon < -150) | (lon > 165))
    remote_pacific = (lat.between(-25, -10) & lon.between(160, 180)) | (lat.between(-25, -10) & lon.between(-180, -170))

    # felt rules
    out["felt__large_shallow"] = ((mag >= 5.0) & (dep < 100)).astype(int)
    out["felt__dense_network"] = ((nst >= 100) & (gap <= 100)).astype(int)
    out["felt__california"] = (calif & (mag >= 2.8)).astype(int)
    out["felt__japan_moderate"] = (japan & (mag >= 4.0)).astype(int)
    out["felt__conus_moderate"] = (conus & (mag >= 3.0) & (dep < 50)).astype(int)
    out["felt__se_asia_mod_shallow"] = (philippines_indo & (mag >= 4.8) & (dep < 100)).astype(int)
    out["felt__close_station_low_gap"] = ((dmin < 0.1) & (gap < 60)).astype(int)

    # not_felt rules
    out["not_felt__small_mag"] = (mag < 3.5).astype(int)
    out["not_felt__aleutians"] = (aleutians & (mag < 4.5)).astype(int)
    out["not_felt__high_gap"] = (gap >= 180).astype(int)
    out["not_felt__few_stations"] = (nst < 30).astype(int)
    out["not_felt__far_station"] = (dmin >= 3.0).astype(int)
    out["not_felt__deep"] = (dep >= 250).astype(int)
    out["not_felt__remote_pacific"] = remote_pacific.astype(int)
    out["not_felt__moderate_offshore"] = ((mag < 4.5) & (gap > 120)).astype(int)
    return out
