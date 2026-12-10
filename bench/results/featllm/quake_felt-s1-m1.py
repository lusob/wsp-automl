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
    dist = df["nearest_station_deg"]

    # Populated regions (rough boxes)
    conus = lat.between(24, 50) & lon.between(-125, -66)
    west_coast = lat.between(32, 49) & lon.between(-125, -114)
    central_america = lat.between(5, 20) & lon.between(-95, -77)
    japan_europe = (lat.between(30, 46) & lon.between(128, 146)) | (lat.between(35, 48) & lon.between(-10, 30))
    remote_ocean_lat = (lat.abs() > 60) | (lat < -30)
    aleutian = lat.between(50, 56) & ((lon < -160) | (lon > 165))

    # felt rules
    out["felt__conus_dense_network"] = (conus & (dist < 0.3) & (nst >= 30)).astype(int)
    out["felt__west_coast_shallow"] = (west_coast & (dep < 30)).astype(int)
    out["felt__central_america_m45"] = (central_america & (mag >= 4.5) & (dep < 100)).astype(int)
    out["felt__strong_shallow_near_land"] = ((mag >= 5.5) & (dep < 70) & (dist < 2)).astype(int)
    out["felt__populated_moderate"] = ((conus | japan_europe | central_america) & (mag >= 3.5) & (dep < 70)).astype(int)
    out["felt__very_close_station_low_gap"] = ((dist < 0.1) & (gap < 90) & (dep < 40)).astype(int)

    # not_felt rules
    out["not_felt__high_gap"] = (gap > 180).astype(int)
    out["not_felt__far_from_station"] = (dist > 2.5).astype(int)
    out["not_felt__deep"] = (dep > 300).astype(int)
    out["not_felt__aleutian_remote"] = aleutian.astype(int)
    out["not_felt__small_outside_conus"] = ((mag < 3.5) & ~conus).astype(int)
    out["not_felt__polar_or_southern_ocean"] = remote_ocean_lat.astype(int)
    out["not_felt__few_stations"] = (nst < 20).astype(int)
    out["not_felt__default_depth10_nonUS"] = ((dep == 10) & ~conus & ~central_america & (mag < 5.5)).astype(int)

    return out
