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
    hour = df["utc_hour"]

    # Populated regions of contiguous US (excluding Alaska/Aleutians)
    conus = lat.between(24, 50) & lon.between(-125, -66)
    california = lat.between(32, 42) & lon.between(-125, -114)
    pac_nw = lat.between(42, 49.5) & lon.between(-125, -116)
    cent_am = lat.between(5, 20) & lon.between(-92, -77)
    japan_eu = (lat.between(30, 46) & lon.between(128, 146)) | (lat.between(35, 47) & lon.between(-10, 30))
    alaska_aleut = (lat > 50) & ((lon < -130) | (lon > 160))
    remote_ocean = dmin > 3

    # ---- felt rules ----
    out["felt__conus_shallow"] = (conus & (dep < 30)).astype(int)
    out["felt__dense_network_close"] = ((dmin < 0.1) & (nst >= 40) & (gap < 90)).astype(int)
    out["felt__west_coast"] = ((california | pac_nw) & (mag >= 2.5)).astype(int)
    out["felt__strong_shallow"] = ((mag >= 5.5) & (dep < 70) & (dmin < 2)).astype(int)
    out["felt__central_america_mod"] = (cent_am & (mag >= 4.5) & (dep < 80)).astype(int)
    out["felt__populated_region_m4"] = (japan_eu & (mag >= 4.0) & (dep < 100)).astype(int)
    out["felt__texas_basin_m3"] = (lat.between(28, 37) & lon.between(-106, -94) & (mag >= 3.3)).astype(int)

    # ---- not_felt rules ----
    out["not_felt__alaska_aleutians"] = alaska_aleut.astype(int)
    out["not_felt__far_from_station"] = remote_ocean.astype(int)
    out["not_felt__deep"] = (dep > 300).astype(int)
    out["not_felt__large_gap"] = (gap > 200).astype(int)
    out["not_felt__small_non_conus"] = ((mag < 4.0) & ~conus).astype(int)
    out["not_felt__intermediate_depth_small"] = ((dep > 70) & (mag < 5.0)).astype(int)
    out["not_felt__fixed_depth_10_offshore"] = ((dep == 10) & ~conus & (dmin > 1)).astype(int)
    out["not_felt__arctic_or_southern"] = ((lat > 60) | (lat < -30)).astype(int)

    return out
