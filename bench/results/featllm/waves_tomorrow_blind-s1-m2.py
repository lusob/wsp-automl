import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < -5).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.9).astype(int)
    out["c0__f9_low"] = (df["f9"] < 8.1).astype(int)
    out["c0__f5_low"] = (df["f5"] < -33.3).astype(int)
    out["c0__f4_low"] = (df["f4"] < 10).astype(int)
    out["c0__f1_low"] = (df["f1"] < 42.5).astype(int)
    out["c0__f11_high_f10_neg"] = ((df["f11"] > 60) & (df["f10"] < 0)).astype(int)

    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > -2).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.5).astype(int)
    out["c1__f9_high"] = (df["f9"] > 8.5).astype(int)
    out["c1__f5_high"] = (df["f5"] > -32).astype(int)
    out["c1__f4_high"] = (df["f4"] > 12.5).astype(int)
    out["c1__f1_high"] = (df["f1"] > 43.7).astype(int)
    out["c1__f11_mid"] = ((df["f11"] > 43) & (df["f11"] < 56)).astype(int)

    return out
