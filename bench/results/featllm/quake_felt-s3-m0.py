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

    # Populated / instrumented regions
    calif = lat.between(32, 42) & lon.between(-125, -114)
    japan = lat.between(30, 46) & lon.between(128, 146)
    indonesia_phil = lat.between(-11, 20) & lon.between(95, 130)
    aleutians = lat.between(50, 66) & ((lon < -140) | (lon > 170))
    remote_pacific = (lat.between(-25, 15) & lon.between(150, 180)) | (lat.between(-25, -10) & (lon < -170))

    # felt rules
    out["felt__dense_network"] = (nst >= 100).astype(int)
    out["felt__california"] = (calif & (mag >= 2.5)).astype(int)
    out["felt__japan_moderate"] = (japan & (mag >= 4.0) & (dep < 100)).astype(int)
    out["felt__strong_shallow"] = ((mag >= 4.8) & (dep < 80)).astype(int)
    out["felt__indo_phil_strong"] = (indonesia_phil & (mag >= 4.8) & (dep < 100)).astype(int)
    out["felt__close_station_good_gap"] = ((dmin < 0.2) & (gap < 90)).astype(int)
    out["felt__big_any_depth"] = (mag >= 5.8).astype(int)

    # not_felt rules
    out["not_felt__small_mag"] = (mag < 3.5).astype(int) & (~calif).astype(int)
    out["not_felt__aleutians"] = (aleutians & (mag < 4.5)).astype(int)
    out["not_felt__large_gap"] = (gap >= 180).astype(int)
    out["not_felt__few_stations"] = (nst < 30).astype(int)
    out["not_felt__very_deep"] = ((dep >= 250) & (mag < 6.0)).astype(int)
    out["not_felt__remote_pacific"] = (remote_pacific & (mag < 5.5)).astype(int)
    out["not_felt__far_station"] = (dmin >= 3.0).astype(int)
    out["not_felt__moderate_offshore"] = ((mag < 4.8) & (dmin >= 1.0) & (nst < 70)).astype(int)

    return out
