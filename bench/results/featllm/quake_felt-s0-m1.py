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

    # Populated land regions likely to generate DYFI reports
    india = lat.between(5, 37) & lon.between(65, 95)
    philippines = lat.between(4, 21) & lon.between(116, 128)
    alaska_interior = lat.between(58, 70) & lon.between(-160, -140)
    conus = lat.between(25, 49) & lon.between(-123, -67)
    japan = lat.between(30, 46) & lon.between(129, 146)
    indonesia_land = lat.between(-9, 6) & lon.between(95, 120)
    mediterranean = lat.between(30, 45) & lon.between(-10, 45)

    # Remote ocean / sparsely populated regions
    aleutians = lat.between(50, 57) & (lon.between(-180, -155) | (lon > 170))
    tonga_fiji = lat.between(-30, -12) & ((lon < -170) | (lon > 165))
    mid_atlantic = lon.between(-45, -15) & lat.between(-60, 70)
    pacific_offshore_west = lon.between(-130, -124.2) & lat.between(38, 50)

    # felt
    out["felt__large_mag"] = (mag >= 5.0).astype(int)
    out["felt__mod_shallow_populated"] = ((mag >= 4.0) & (dep <= 80) &
                                          (india | philippines | conus | mediterranean | indonesia_land)).astype(int)
    out["felt__dense_network_local"] = ((nst >= 80) & (gap <= 60) & (dist <= 0.5)).astype(int)
    out["felt__alaska_interior"] = (alaska_interior & (mag >= 3.0)).astype(int)
    out["felt__conus_onshore"] = (conus & (lon > -124.2) & (mag >= 2.5) & (dep <= 30)).astype(int)
    out["felt__japan_shallow_strong"] = (japan & (mag >= 4.8) & (dep <= 60)).astype(int)
    out["felt__many_stations_mag"] = ((nst >= 140) & (mag >= 4.8) & (dep <= 100)).astype(int)

    # not_felt
    out["not_felt__small_mag"] = (mag < 3.5).astype(int)
    out["not_felt__deep"] = (dep >= 150).astype(int)
    out["not_felt__aleutians"] = aleutians.astype(int)
    out["not_felt__tonga_fiji_vanuatu"] = tonga_fiji.astype(int)
    out["not_felt__mid_atlantic"] = mid_atlantic.astype(int)
    out["not_felt__large_gap"] = (gap >= 200).astype(int)
    out["not_felt__offshore_oregon_ca"] = pacific_offshore_west.astype(int)
    out["not_felt__few_stations_modmag"] = ((nst <= 30) & (mag < 4.8)).astype(int)

    return out
