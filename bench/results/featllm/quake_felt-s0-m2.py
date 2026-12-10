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

    # Populated land regions (rough boxes)
    conus = lat.between(24, 50) & lon.between(-125, -66)
    alaska_interior = lat.between(58, 66) & lon.between(-155, -140)
    philippines_indo = lat.between(-10, 20) & lon.between(95, 128)
    s_asia = lat.between(5, 40) & lon.between(60, 100)
    japan = lat.between(30, 45) & lon.between(129, 146)
    europe_med = lat.between(30, 60) & lon.between(-10, 45)
    latam_land = lat.between(-40, 20) & lon.between(-82, -60)
    populated = conus | alaska_interior | philippines_indo | s_asia | japan | europe_med | latam_land

    # Remote ocean / sparsely populated regions
    aleutians = lat.between(50, 57) & ((lon < -150) | (lon > 170))
    sw_pacific = lat.between(-30, -5) & ((lon > 150) | (lon < -170))
    mid_atlantic = lon.between(-45, -15) & lat.between(-60, 70)
    remote = aleutians | sw_pacific | mid_atlantic

    # felt rules
    out["felt__mag_ge_5"] = (mag >= 5.0).astype(int)
    out["felt__mag4_shallow_populated"] = ((mag >= 4.0) & (dep <= 80) & populated).astype(int)
    out["felt__many_stations_small_gap"] = ((nst >= 80) & (gap <= 60)).astype(int)
    out["felt__dense_net_close_station_mag3"] = ((dmin <= 0.3) & (mag >= 3.0) & (gap <= 120)).astype(int)
    out["felt__mag45_shallow_any"] = ((mag >= 4.5) & (dep <= 75) & ~remote).astype(int)
    out["felt__daytime_populated_mag35"] = ((mag >= 3.5) & populated & hr.between(0, 23)).astype(int)

    # not_felt rules
    out["not_felt__small_mag"] = (mag < 3.0).astype(int)
    out["not_felt__deep"] = (dep >= 100).astype(int)
    out["not_felt__large_gap"] = (gap >= 200).astype(int)
    out["not_felt__remote_region"] = remote.astype(int)
    out["not_felt__far_station_mod_mag"] = ((dmin >= 2.5) & (mag < 5.0)).astype(int)
    out["not_felt__few_stations"] = ((nst < 30) & (mag < 4.8)).astype(int)
    out["not_felt__offshore_west_coast"] = (lat.between(38, 50) & (lon < -124.2)).astype(int)
    out["not_felt__mag_under_4_not_dense"] = ((mag < 4.0) & (nst < 60)).astype(int)

    return out
