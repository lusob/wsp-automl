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
    hr = df["utc_hour"]

    # Contiguous US (excluding Hawaii/Alaska): dense population + DYFI awareness
    conus = lat.between(24, 50) & lon.between(-125, -66)
    # Populated continental / inhabited regions (rough boxes)
    europe = lat.between(35, 60) & lon.between(-10, 40)
    japan_taiwan = lat.between(22, 46) & lon.between(120, 146)
    latam_land = lat.between(-40, 20) & lon.between(-92, -65)
    china_iran = lat.between(25, 45) & lon.between(45, 110)
    populated = conus | europe | japan_taiwan | latam_land | china_iran

    # Remote oceanic / sparsely populated regions
    aleutians_ak_offshore = (lat > 50) & ((lon < -150) | (lon > 150))
    sw_pacific = (lat < -10) & ((lon > 160) | (lon < -170))
    southern_ocean = lat < -45
    remote = aleutians_ak_offshore | sw_pacific | southern_ocean

    # ---- felt ----
    out["felt__conus_any_mag"] = (conus & (mag >= 2.5) & (dep < 40)).astype(int)
    out["felt__large_shallow_populated"] = (populated & (mag >= 4.5) & (dep < 100)).astype(int)
    out["felt__mag55_shallow"] = ((mag >= 5.5) & (dep < 70) & ~remote).astype(int)
    out["felt__many_stations"] = ((nst >= 100) & (dep < 100)).astype(int)
    out["felt__dense_network_low_gap"] = ((dmin < 0.5) & (gap < 90) & conus).astype(int)
    out["felt__mag5_near_land"] = ((mag >= 5.0) & (dmin < 2.0) & (dep < 70)).astype(int)

    # ---- not_felt ----
    out["not_felt__remote_ocean"] = remote.astype(int)
    out["not_felt__deep_focus"] = (dep >= 300).astype(int)
    out["not_felt__small_mag_outside_conus"] = ((mag < 4.0) & ~conus).astype(int)
    out["not_felt__large_gap"] = (gap >= 180).astype(int)
    out["not_felt__far_station"] = (dmin >= 4.0).astype(int)
    out["not_felt__few_stations"] = (nst < 30).astype(int)
    out["not_felt__moderate_mag_not_populated"] = ((mag < 5.0) & ~populated).astype(int)
    out["not_felt__hawaii_small"] = (lat.between(18, 23) & lon.between(-161, -154) & (mag < 3.5)).astype(int)

    return out.fillna(0).astype(int)
