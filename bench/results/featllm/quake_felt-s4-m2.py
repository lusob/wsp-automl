import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    mag = df["magnitude"]
    depth = df["depth_km"]
    lat = df["latitude"]
    lon = df["longitude"]
    nst = df["n_stations"]
    gap = df["azimuthal_gap_deg"]
    dmin = df["nearest_station_deg"]
    hour = df["utc_hour"]

    # Populated, well-instrumented regions (DYFI-heavy)
    conus = lat.between(24, 50) & lon.between(-125, -66)
    california = lat.between(32, 42) & lon.between(-125, -114)
    japan_taiwan = lat.between(20, 46) & lon.between(119, 146)
    chile_peru = lat.between(-45, -5) & lon.between(-80, -68)
    mexico_ca = lat.between(8, 24) & lon.between(-106, -83)
    europe_med = lat.between(34, 60) & lon.between(-10, 45)
    china_himalaya = lat.between(22, 42) & lon.between(70, 110)
    populated = (conus | japan_taiwan | chile_peru | mexico_ca
                 | europe_med | china_himalaya)

    # Remote / sparsely populated regions
    alaska_aleutians = (lat > 50) & ((lon < -130) | (lon > 170))
    remote_ocean = (dmin > 3) | (gap > 200)
    sw_pacific = lat.between(-35, 0) & ((lon > 140) | (lon < -170))
    mid_atlantic = lat.between(-60, 70) & lon.between(-45, -15)

    # --- felt rules ---
    out["felt__large_mag"] = (mag >= 5.5).astype(int)
    out["felt__mag5_near_station"] = ((mag >= 4.8) & (dmin < 0.5)).astype(int)
    out["felt__california_any"] = (california & (mag >= 2.5)).astype(int)
    out["felt__populated_mod_mag"] = (populated & (mag >= 4.0)).astype(int)
    out["felt__many_stations_close"] = ((nst >= 100) & (dmin < 1.0) & (mag >= 4.0)).astype(int)
    out["felt__mag45_shallow_lowgap"] = ((mag >= 4.5) & (depth < 70) & (gap < 60) & (dmin < 2)).astype(int)
    out["felt__conus_mag3"] = (conus & (mag >= 3.0)).astype(int)

    # --- not_felt rules ---
    out["not_felt__small_mag"] = ((mag < 3.5) & ~california).astype(int)
    out["not_felt__alaska_aleutians"] = (alaska_aleutians & (mag < 4.5)).astype(int)
    out["not_felt__far_station"] = ((dmin > 2.0) & (mag < 5.5)).astype(int)
    out["not_felt__high_gap"] = ((gap > 120) & (mag < 5.0) & ~populated).astype(int)
    out["not_felt__sw_pacific"] = (sw_pacific & (mag < 5.5)).astype(int)
    out["not_felt__mid_atlantic_ridge"] = (mid_atlantic & (mag < 6.0)).astype(int)
    out["not_felt__deep_moderate"] = ((depth > 100) & (mag < 5.0)).astype(int)
    out["not_felt__remote_few_stations"] = (remote_ocean & (nst < 30) & (mag < 5.0)).astype(int)

    return out
