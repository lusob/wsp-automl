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

    # Populated continental US (excluding Alaska/Hawaii/Aleutians)
    conus = (lat.between(24, 50)) & (lon.between(-125, -66))
    # Densely populated / DYFI-active regions outside CONUS
    pop_region = (
        (lat.between(12, 20) & lon.between(-106, -86))      # Mexico/Central America inland
        | (lat.between(20, 45) & lon.between(95, 125))      # China
        | (lat.between(30, 46) & lon.between(128, 146))     # Japan
        | (lat.between(35, 48) & lon.between(-10, 30))      # Europe/Mediterranean
        | (lat.between(-45, -10) & lon.between(-80, -65))   # Chile/Peru
        | (lat.between(17.5, 18.6) & lon.between(-67.3, -65.2))  # Puerto Rico onshore
    )
    remote_ocean = (
        (lat < -45)
        | (lat.between(-35, -10) & ((lon > 160) | (lon < -170)))  # Tonga/Fiji/Kermadec/Vanuatu
        | ((lon.abs() < 40) & lat.between(-60, 60) & (lon.between(-45, -15)))  # mid-Atlantic
    )
    alaska_aleut = (lat > 50) & ((lon < -140) | (lon > 150))

    # felt rules
    out["felt__conus_dense_network"] = (conus & (dist < 0.5) & (gap < 120)).astype(int)
    out["felt__big_shallow"] = ((mag >= 5.0) & (dep < 100)).astype(int)
    out["felt__many_stations"] = (nst >= 100).astype(int)
    out["felt__populated_region_mod"] = (pop_region & (mag >= 4.0) & (dep < 150)).astype(int)
    out["felt__conus_m2_5plus"] = (conus & (mag >= 2.5) & (dep < 40)).astype(int)
    out["felt__strong_any"] = (mag >= 5.5).astype(int)

    # not_felt rules
    out["not_felt__deep_focus"] = (dep >= 300).astype(int)
    out["not_felt__far_from_station"] = (dist >= 3.0).astype(int)
    out["not_felt__large_gap"] = (gap >= 180).astype(int)
    out["not_felt__alaska_aleutian_small"] = (alaska_aleut & (mag < 4.5)).astype(int)
    out["not_felt__remote_ocean"] = remote_ocean.astype(int)
    out["not_felt__small_non_conus"] = ((mag < 4.0) & ~conus).astype(int)
    out["not_felt__hawaii_small"] = (lat.between(18, 23) & lon.between(-161, -154) & (mag < 3.5)).astype(int)
    out["not_felt__few_stations_modmag"] = ((nst < 40) & (mag < 5.0) & ~conus).astype(int)

    return out
