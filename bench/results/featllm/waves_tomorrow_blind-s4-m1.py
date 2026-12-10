import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.25).astype(int)
    out["c0__low_f4"] = (df["f4"] < 10).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.9).astype(int)
    out["c0__very_neg_f10"] = (df["f10"] < -6).astype(int)
    out["c0__low_f5"] = (df["f5"] < -34.8).astype(int)
    out["c0__low_f7"] = (df["f7"] < -24.1).astype(int)
    out["c0__high_f11_low_f4"] = ((df["f11"] > 56) & (df["f4"] < 10)).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.25).astype(int)
    out["c1__high_f4"] = (df["f4"] > 11).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.5).astype(int)
    out["c1__pos_f10"] = (df["f10"] > 0).astype(int)
    out["c1__high_f5"] = (df["f5"] > -33).astype(int)
    out["c1__high_f7"] = (df["f7"] > -23.6).astype(int)
    out["c1__high_f9_low_f11"] = ((df["f9"] > 8.5) & (df["f11"] < 55)).astype(int)
    return out
