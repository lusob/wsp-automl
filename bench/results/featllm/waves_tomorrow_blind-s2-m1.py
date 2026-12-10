import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.1).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.85).astype(int)
    out["c0__low_f4"] = (df["f4"] < 11.0).astype(int)
    out["c0__very_neg_f10"] = (df["f10"] < -6.0).astype(int)
    out["c0__low_f1"] = (df["f1"] < 41.7).astype(int)
    out["c0__extreme_f7"] = ((df["f7"] < -24.8) | (df["f7"] > -21.0)).astype(int)
    out["c0__high_f11_low_f4"] = ((df["f11"] > 61.5) & (df["f4"] < 11.0)).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.3).astype(int)
    out["c1__mid_f2"] = (df["f2"] < 49.3).astype(int)
    out["c1__high_f4"] = (df["f4"] > 12.0).astype(int)
    out["c1__f10_not_low"] = (df["f10"] > -3.0).astype(int)
    out["c1__f9_f4_combo"] = ((df["f9"] > 8.0) & (df["f4"] > 11.0) & (df["f2"] < 50.0)).astype(int)
    out["c1__mid_f7"] = ((df["f7"] > -24.0) & (df["f7"] < -22.0)).astype(int)
    return out
