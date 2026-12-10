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

    # Populated / well-instrumented regions (rough boxes)
    conus = lat.between(24, 50) & lon.between(-125, -66)
    california = lat.between(32, 42) & lon.between(-125, -114)
    japan_taiwan = lat.between(22, 46) & lon.between(120, 146)
    china = lat.between(20, 45) & lon.between(95, 122)
    chile_peru_coast = lat.between(-45, -5) & lon.between(-76, -68)
    mediterranean = lat.between(30, 47) & lon.between(-10, 45)
    mexico_ca = lat.between(8, 24) & lon.between(-106, -82)
    populated = conus | japan_taiwan | china | chile_peru_coast | mediterranean | mexico_ca

    # Remote / sparsely populated regions
    aleutian_alaska = (lat > 50) & ((lon < -130) | (lon > 165))
    sw_pacific = (lat < 0) & ((lon > 150) | (lon < -170))
    mid_atlantic = lon.between(-45, -10) & lat.between(-60, 70)
    remote = aleutian_alaska | sw_pacific | mid_atlantic

    # ---- felt rules ----
    out["felt__strong_mag"] = (mag >= 5.3).astype(int)
    out["felt__mod_mag_populated"] = ((mag >= 4.0) & populated).astype(int)
    out["felt__california_any"] = ((mag >= 3.0) & california).astype(int)
    out["felt__close_station_mod_mag"] = ((dmin < 0.4) & (mag >= 4.0)).astype(int)
    out["felt__dense_network_mod_mag"] = ((nst >= 100) & (mag >= 4.5) & (dmin < 5)).astype(int)
    out["felt__shallowish_m45_near_land"] = ((mag >= 4.5) & (dep < 70) & (dmin < 0.5)).astype(int)

    # ---- not_felt rules ----
    out["not_felt__small_mag"] = (mag < 3.5).astype(int)
    out["not_felt__remote_region"] = (remote & (mag < 5.5)).astype(int)
    out["not_felt__far_from_stations"] = (dmin > 1.0).astype(int)
    out["not_felt__large_gap"] = (gap > 180).astype(int)
    out["not_felt__few_stations"] = (nst < 30).astype(int)
    out["not_felt__deep_moderate"] = ((dep > 100) & (mag < 5.5)).astype(int)
    out["not_felt__mid_ocean"] = (dmin > 8).astype(int)

    return out
