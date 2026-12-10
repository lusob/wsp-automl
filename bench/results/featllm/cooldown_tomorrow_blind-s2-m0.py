import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence: every c0 row has f14 at or below about -18.5
    out["c0__f14_low"] = (df["f14"] < -18.4).astype(int)
    out["c0__f14_very_low"] = (df["f14"] < -19.3).astype(int)
    out["c0__f5_near_floor"] = ((df["f5"] >= -16.35) & (df["f5"] <= -15.9)).astype(int)
    out["c0__f14_low_f5_floor"] = ((df["f14"] < -18.4) & (df["f5"] >= -16.35)).astype(int)
    out["c0__f13_mid"] = ((df["f13"] > -34.5) & (df["f13"] < -30.5)).astype(int)
    out["c0__f14_low_f12_high"] = ((df["f14"] < -18.0) & (df["f12"] > -9.5)).astype(int)

    # c1 evidence
    out["c1__f14_high"] = (df["f14"] > -18.0).astype(int)
    out["c1__f14_very_high"] = (df["f14"] > -15.0).astype(int)
    out["c1__f5_low"] = (df["f5"] < -16.35).astype(int)
    out["c1__f12_very_low"] = (df["f12"] < -12.0).astype(int)
    out["c1__f13_extreme"] = ((df["f13"] < -35.0) | (df["f13"] > -30.0)).astype(int)
    out["c1__f14_high_f9_mid"] = ((df["f14"] > -18.0) & (df["f9"] > 40)).astype(int)

    return out
