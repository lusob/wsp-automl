import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence: extreme / atypical values
    out["c0__f4_very_low"] = (df["f4"] < -40).astype(int)
    out["c0__f10_high"] = (df["f10"] > 54).astype(int)
    out["c0__f14_low"] = (df["f14"] < -18.3).astype(int)
    out["c0__f9_low"] = (df["f9"] < 42.1).astype(int)
    out["c0__f13_extreme"] = ((df["f13"] > -26.5) | (df["f13"] < -37)).astype(int)
    out["c0__f11_extreme"] = ((df["f11"] > 58) | (df["f11"] < 46)).astype(int)
    out["c0__f3_high"] = (df["f3"] > -494).astype(int)
    out["c0__f8_extreme"] = ((df["f8"] > 35.3) | (df["f8"] < 32.8)).astype(int)
    # c1 evidence: typical central values
    out["c1__f9_mid"] = (df["f9"].between(42.2, 46.5)).astype(int)
    out["c1__f14_high"] = (df["f14"] > -18).astype(int)
    out["c1__f10_moderate"] = (df["f10"] < 54).astype(int)
    out["c1__f4_mid"] = (df["f4"].between(-39.5, -27.5)).astype(int)
    out["c1__f13_mid"] = (df["f13"].between(-36, -27.5)).astype(int)
    out["c1__f11_mid"] = (df["f11"].between(47.5, 57.5)).astype(int)
    out["c1__f3_mid"] = (df["f3"].between(-506, -494.5)).astype(int)
    return out
