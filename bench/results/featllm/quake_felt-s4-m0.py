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

    # Populated / dense-network regions (rough boxes)
    calif = lat.between(32, 42) & lon.between(-125, -114)
    japan_taiwan = lat.between(20, 46) & lon.between(119, 146)
    chile_peru_coast = lat.between(-45, -5) & lon.between(-76, -68)
    china_himalaya = lat.between(22, 45) & lon.between(75, 120)
    mediterranean = lat.between(30, 47) & lon.between(-10, 45)
    conus = lat.between(25, 50) & lon.between(-125, -66)
    populated = calif | japan_taiwan | chile_peru_coast | china_himalaya | mediterranean | conus

    # Remote regions
    aleutians_alaska = (lat > 50) & ((lon < -140) | (lon > 170))
    open_ocean_mid_atl = lon.between(-50, -15) & lat.between(-60, 60)
    sw_pacific = (lat < 0) & ((lon > 150) | (lon < -170))

    # --- felt rules ---
    out["felt__large_mag"] = (mag >= 5.3).fillna(False).astype(int)
    out["felt__mod_mag_close_station"] = ((mag >= 4.5) & (dmin < 0.5)).fillna(False).astype(int)
    out["felt__populated_region_mag4"] = (populated & (mag >= 4.0)).fillna(False).astype(int)
    out["felt__dense_network_mag"] = ((nst >= 100) & (mag >= 4.5) & (dmin < 5)).fillna(False).astype(int)
    out["felt__shallow_mod_near_land"] = ((mag >= 4.5) & (dep < 70) & (dmin < 0.5)).fillna(False).astype(int)
    out["felt__small_gap_strong"] = ((gap < 60) & (mag >= 4.5) & (dmin < 5)).fillna(False).astype(int)

    # --- not_felt rules ---
    out["not_felt__small_mag"] = (mag < 3.5).fillna(False).astype(int)
    out["not_felt__far_station"] = (dmin > 2.0).fillna(False).astype(int)
    out["not_felt__large_gap"] = (gap > 180).fillna(False).astype(int)
    out["not_felt__aleutians_alaska_small"] = (aleutians_alaska & (mag < 4.5)).fillna(False).astype(int)
    out["not_felt__mid_ocean"] = (open_ocean_mid_atl & (dmin > 5)).fillna(False).astype(int)
    out["not_felt__sw_pacific_moderate"] = (sw_pacific & (mag < 5.5)).fillna(False).astype(int)
    out["not_felt__few_stations"] = ((nst < 20) & (mag < 5.0)).fillna(False).astype(int)
    out["not_felt__deep_moderate"] = ((dep > 100) & (mag < 5.0)).fillna(False).astype(int)

    return out
