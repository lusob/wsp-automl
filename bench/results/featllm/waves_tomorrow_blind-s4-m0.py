import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.0).astype(int)
    out["c0__low_f4"] = (df["f4"] < 9.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.9).astype(int)
    out["c0__very_neg_f10"] = (df["f10"] < -5.4).astype(int)
    out["c0__low_f9_high_f11"] = ((df["f9"] < 8.1) & (df["f11"] > 55)).astype(int)
    out["c0__low_f1"] = (df["f1"] < 42.0).astype(int)
    out["c0__low_f5"] = (df["f5"] < -35.0).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.25).astype(int)
    out["c1__high_f4"] = (df["f4"] > 11.0).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.0).astype(int)
    out["c1__pos_f10_high_f9"] = ((df["f10"] > 0) & (df["f9"] > 8.0)).astype(int)
    out["c1__low_f11"] = (df["f11"] < 55.0).astype(int)
    out["c1__high_f5"] = (df["f5"] > -33.0).astype(int)
    out["c1__f4_f9_combo"] = ((df["f4"] > 10) & (df["f9"] > 8.1)).astype(int)
    return out
