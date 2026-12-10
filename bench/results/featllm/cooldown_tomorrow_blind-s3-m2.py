import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 rules
    out["c0__f9_low"] = (df["f9"] < 44.0).astype(int)
    out["c0__f9_very_low"] = (df["f9"] < 41.0).astype(int)
    out["c0__f1_mid"] = ((df["f1"] >= 7.5) & (df["f1"] <= 14.0)).astype(int)
    out["c0__f10_high"] = (df["f10"] >= 50.5).astype(int)
    out["c0__f14_mid"] = ((df["f14"] <= -12.5) & (df["f14"] >= -20.0)).astype(int)
    out["c0__f12_low"] = (df["f12"] < -7.5).astype(int)
    out["c0__f1mid_f9low"] = ((df["f1"] >= 7.5) & (df["f1"] <= 14.0) & (df["f9"] < 44.0)).astype(int)

    # c1 rules
    out["c1__f1_low"] = (df["f1"] < 7.0).astype(int)
    out["c1__f1_high"] = (df["f1"] > 14.5).astype(int)
    out["c1__f9_high"] = (df["f9"] > 44.5).astype(int)
    out["c1__f10_low"] = (df["f10"] < 47.0).astype(int)
    out["c1__f12_high"] = (df["f12"] > -7.0).astype(int)
    out["c1__f14_extreme"] = ((df["f14"] > -12.0) | (df["f14"] < -21.0)).astype(int)
    out["c1__f13_high"] = (df["f13"] > -29.0).astype(int)

    return out
