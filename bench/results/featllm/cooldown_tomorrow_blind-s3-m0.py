import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f1_mid"] = ((df["f1"] >= 7.5) & (df["f1"] <= 14.0)).astype(int)
    out["c0__f9_low"] = (df["f9"] < 43.8).astype(int)
    out["c0__f12_mid"] = ((df["f12"] >= -12.2) & (df["f12"] <= -7.5)).astype(int)
    out["c0__f14_mid"] = ((df["f14"] >= -19.6) & (df["f14"] <= -12.5)).astype(int)
    out["c0__f2_high"] = (df["f2"] > 36.6).astype(int)
    out["c0__f5_low"] = (df["f5"] < -17.5).astype(int)
    out["c0__f13_mid"] = ((df["f13"] >= -35.3) & (df["f13"] <= -27.0)).astype(int)

    # c1 evidence
    out["c1__f1_extreme"] = ((df["f1"] < 7.0) | (df["f1"] > 14.5)).astype(int)
    out["c1__f9_high"] = (df["f9"] > 44.0).astype(int)
    out["c1__f12_high"] = (df["f12"] > -7.0).astype(int)
    out["c1__f14_outside"] = ((df["f14"] > -12.0) | (df["f14"] < -20.0)).astype(int)
    out["c1__f13_outer"] = ((df["f13"] < -35.5) | (df["f13"] > -27.0)).astype(int)
    out["c1__f10_low"] = (df["f10"] < 47.5).astype(int)
    out["c1__f12_very_low"] = (df["f12"] < -12.3).astype(int)

    return out
