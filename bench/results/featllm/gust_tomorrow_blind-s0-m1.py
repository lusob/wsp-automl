import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f1_mid"] = ((df["f1"] > 5.5) & (df["f1"] < 9.0)).astype(int)
    out["c1__f13_low"] = (df["f13"] < -33.5).astype(int)
    out["c1__f14_low"] = (df["f14"] < -30.0).astype(int)
    out["c1__f12_mid_low"] = ((df["f12"] < -8.5) & (df["f12"] > -12.5)).astype(int)
    out["c1__f5_not_floor"] = ((df["f5"] < -16.0) & (df["f5"] > -17.2)).astype(int)
    out["c1__f2_low"] = (df["f2"] < 37.2).astype(int)
    out["c1__f10_low"] = (df["f10"] < 46.0).astype(int)
    # c0 evidence
    out["c0__f5_floor"] = (df["f5"] > -15.995).astype(int)
    out["c0__f12_high"] = (df["f12"] > -8.0).astype(int)
    out["c0__f13_high"] = (df["f13"] > -31.0).astype(int)
    out["c0__f14_high"] = (df["f14"] > -27.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 37.4).astype(int)
    out["c0__f1_extreme"] = ((df["f1"] < 4.0) | (df["f1"] > 15.0)).astype(int)
    out["c0__f10_high"] = (df["f10"] > 52.5).astype(int)
    return out
