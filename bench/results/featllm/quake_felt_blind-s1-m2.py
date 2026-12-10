import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence: tight cluster of f1 in 12-14, f2 near 18, low f6, high f8, high f5
    out["c0__f1_mid"] = df["f1"].between(12.0, 14.0).astype(int)
    out["c0__f2_near18"] = df["f2"].between(17.9, 18.3).astype(int)
    out["c0__f6_low"] = (df["f6"] < 23.75).astype(int)
    out["c0__f8_high"] = (df["f8"] > -5.2).astype(int)
    out["c0__f5_high"] = (df["f5"] > 19.3).astype(int)
    out["c0__combo"] = (df["f1"].between(12.0, 14.0) & df["f2"].between(17.9, 18.3) & (df["f6"] < 23.8)).astype(int)

    # c1 evidence: values outside the c0 cluster
    out["c1__f1_extreme"] = ((df["f1"] < 11.8) | (df["f1"] > 14.5)).astype(int)
    out["c1__f2_low"] = (df["f2"] < 17.5).astype(int)
    out["c1__f2_high"] = (df["f2"] > 18.4).astype(int)
    out["c1__f6_high"] = (df["f6"] > 24.0).astype(int)
    out["c1__f8_low"] = (df["f8"] < -7.1).astype(int)
    out["c1__f5_low"] = (df["f5"] < 19.0).astype(int)
    out["c1__f4_extreme"] = ((df["f4"] < -46.5) | (df["f4"] > -41.0)).astype(int)
    return out
