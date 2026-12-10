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
    hr = df["utc_hour"]

    # ---- felt evidence ----
    out["felt__large_mag"] = (mag >= 5.0).astype(int)
    out["felt__mod_mag_shallow"] = ((mag >= 4.5) & (dep <= 70)).astype(int)
    out["felt__many_stations"] = (nst >= 100).astype(int)
    out["felt__small_gap_dense_net"] = ((gap <= 60) & (nst >= 40)).astype(int)
    # Populated continental / near-coast regions (e.g. India, Philippines, Alaska interior, CONUS)
    populated = (
        ((lat.between(5, 35)) & (lon.between(68, 100)))       # South Asia
        | ((lat.between(4, 20)) & (lon.between(118, 128)))    # Philippines
        | ((lat.between(25, 50)) & (lon.between(-125, -65)))  # Contiguous US
        | ((lat.between(60, 66)) & (lon.between(-155, -140))) # Interior Alaska
        | ((lat.between(35, 47)) & (lon.between(5, 30)))      # Southern Europe
    )
    out["felt__populated_region"] = (populated & (mag >= 3.0)).astype(int)
    out["felt__mod_mag_near_station_shallow"] = (
        (mag >= 3.3) & (dist <= 0.3) & (dep <= 40)
    ).astype(int)
    out["felt__daytime_mod_mag"] = ((mag >= 4.0) & (hr.between(12, 16))).astype(int)

    # ---- not_felt evidence ----
    out["not_felt__small_mag"] = (mag < 3.0).astype(int)
    out["not_felt__large_gap"] = (gap >= 200).astype(int)
    out["not_felt__deep"] = (dep >= 100).astype(int)
    # Remote oceanic / island-arc regions (Aleutians, Tonga-Fiji, Vanuatu, mid-Atlantic, Pacific)
    remote = (
        ((lat.between(50, 56)) & ((lon <= -160) | (lon >= 170)))  # Aleutians
        | ((lat.between(-30, -10)) & ((lon >= 160) | (lon <= -170)))  # Tonga/Fiji/Vanuatu/NZ-north
        | ((lon.between(-45, -10)) & (lat.between(-60, 70)))     # Mid-Atlantic ridge
    )
    out["not_felt__remote_ocean"] = remote.astype(int)
    out["not_felt__few_stations"] = (nst <= 25).astype(int)
    out["not_felt__mid_mag_default_depth"] = (
        (mag < 4.8) & (dep.between(9.5, 10.5)) & (nst < 60)
    ).astype(int)
    out["not_felt__far_station_mod_mag"] = ((dist >= 3.0) & (mag < 5.0)).astype(int)

    return out.fillna(0).astype(int)
