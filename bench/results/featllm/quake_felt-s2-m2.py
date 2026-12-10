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

    # Contiguous US (populated, DYFI well known)
    conus = lat.between(24, 50) & lon.between(-125, -66)
    # Other populated regions with frequent DYFI use
    populated = (
        conus
        | (lat.between(5, 35) & lon.between(-118, -77))     # Mexico / Central America
        | (lat.between(-56, 12) & lon.between(-82, -34))    # South America
        | (lat.between(35, 72) & lon.between(-10, 45))      # Europe
        | (lat.between(20, 45) & lon.between(95, 125))      # China / East Asia
        | (lat.between(30, 46) & lon.between(129, 146))     # Japan
        | (lat.between(-11, 20) & lon.between(95, 127))     # Indonesia / Philippines
        | (lat.between(25, 42) & lon.between(25, 75))       # Middle East / Iran / Turkey
    )
    # Remote: Aleutians, Kurils/Kamchatka, Tonga-Fiji, Vanuatu, Southern Ocean, mid-Atlantic
    remote = (
        (lat.between(50, 60) & ((lon < -150) | (lon > 150)))
        | (lat.between(40, 60) & lon.between(145, 170))
        | (lat.between(-35, -10) & ((lon > 170) | (lon < -170)))
        | (lat.between(-25, -10) & lon.between(160, 172))
        | (lat < -50)
        | (lat.between(30, 45) & lon.between(-45, -20))
    )

    # felt rules
    out["felt__large_mag"] = (mag >= 5.4).astype(int)
    out["felt__mag5_shallow_populated"] = ((mag >= 4.8) & (dep < 70) & populated).astype(int)
    out["felt__conus_any"] = (conus & (mag >= 2.5)).astype(int)
    out["felt__dense_network"] = ((nst >= 100) & (dep < 300)).astype(int)
    out["felt__close_station_low_gap"] = ((dmin < 0.5) & (gap < 90) & (dep < 50)).astype(int)
    out["felt__mid_mag_populated_shallow"] = ((mag >= 4.0) & (dep < 50) & populated & (gap < 120)).astype(int)

    # not_felt rules
    out["not_felt__deep_focus"] = (dep >= 300).astype(int)
    out["not_felt__remote_region"] = (remote & (mag < 6.0)).astype(int)
    out["not_felt__high_gap"] = (gap >= 200).astype(int)
    out["not_felt__far_station"] = (dmin >= 4).astype(int)
    out["not_felt__small_offshore_gap"] = ((mag < 3.5) & ~conus).astype(int)
    out["not_felt__few_stations"] = ((nst < 25) & (mag < 5.0)).astype(int)
    out["not_felt__moderate_not_populated"] = ((mag < 5.0) & ~populated).astype(int)

    return out
