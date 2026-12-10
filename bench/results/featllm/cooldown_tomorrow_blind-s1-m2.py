import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f6_high"] = (df["f6"] >= 17.0).astype(int)
    out["c0__f2_low"] = (df["f2"] < 36.8).astype(int)
    out["c0__f3_high"] = (df["f3"] > -497.0).astype(int)
    out["c0__f9_low"] = (df["f9"] < 41.6).astype(int)
    out["c0__f11_high"] = (df["f11"] > 53.0).astype(int)
    out["c0__f14_low"] = (df["f14"] < -16.5).astype(int)
    out["c0__f7_low"] = (df["f7"] < -39.7).astype(int)
    out["c0__f5_low_f6_high"] = ((df["f5"] < -16.3) & (df["f6"] >= 15.99)).astype(int)

    # c1 evidence
    out["c1__f6_low"] = (df["f6"] < 15.0).astype(int)
    out["c1__f2_high"] = (df["f2"] >= 36.9).astype(int)
    out["c1__f3_low"] = (df["f3"] < -498.0).astype(int)
    out["c1__f9_high"] = (df["f9"] > 42.0).astype(int)
    out["c1__f11_low"] = (df["f11"] < 52.0).astype(int)
    out["c1__f4_low"] = (df["f4"] < -34.0).astype(int)
    out["c1__f14_high"] = (df["f14"] > -16.0).astype(int)
    out["c1__f5_flat"] = (df["f5"] >= -16.06).astype(int)

    return out
