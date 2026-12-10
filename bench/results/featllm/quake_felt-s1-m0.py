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

    # Populated, densely instrumented regions
    conus = lat.between(24, 50) & lon.between(-125, -66)
    west_coast = lat.between(32, 49) & lon.between(-125, -114)
    central_america = lat.between(7, 20) & lon.between(-92, -77)
    japan_taiwan = lat.between(22, 46) & lon.between(122, 146)
    europe_med = lat.between(34, 60) & lon.between(-10, 45)

    # Remote regions: Aleutians, Arctic Alaska, open ocean, Tonga deep zone
    aleutians = lat.between(50, 56) & ((lon < -160) | (lon > 170))
    arctic = lat.abs() > 62
    southern_ocean = lat < -30
    tonga_fiji = lat.between(-30, -12) & ((lon > 165) | (lon < -170))

    # ---- felt ----
    out["felt__west_coast_close_station"] = (west_coast & (dmin < 0.2)).astype(int)
    out["felt__conus_shallow_m3"] = (conus & (dep < 30) & (mag >= 3.0)).astype(int)
    out["felt__dense_network_shallow"] = ((dmin < 0.1) & (nst >= 40) & (gap < 90) & (dep < 30)).astype(int)
    out["felt__large_shallow_populated"] = (
        (mag >= 4.8) & (dep < 80) & (central_america | japan_taiwan | europe_med | conus)
    ).astype(int)
    out["felt__very_large"] = ((mag >= 5.8) & (dep < 300)).astype(int)
    out["felt__central_america_m45"] = (central_america & (mag >= 4.5) & (dep < 100)).astype(int)
    out["felt__europe_japan_m4"] = ((europe_med | japan_taiwan) & (mag >= 4.0) & (dep < 60)).astype(int)

    # ---- not_felt ----
    out["not_felt__small_mag"] = (mag < 3.0).astype(int)
    out["not_felt__large_gap"] = (gap > 180).astype(int)
    out["not_felt__far_station"] = (dmin > 3).astype(int)
    out["not_felt__deep"] = (dep > 300).astype(int)
    out["not_felt__remote_region"] = (aleutians | arctic | southern_ocean | tonga_fiji).astype(int)
    out["not_felt__intermediate_depth_moderate"] = ((dep > 70) & (mag < 5.0)).astype(int)
    out["not_felt__moderate_outside_conus"] = ((mag < 4.8) & ~conus & ~europe_med & ~japan_taiwan).astype(int)
    out["not_felt__few_stations_moderate"] = ((nst < 20) & (mag < 4.6)).astype(int)

    return out
