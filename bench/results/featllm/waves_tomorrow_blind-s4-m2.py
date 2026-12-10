import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.1).astype(int)
    out["c0__low_f4"] = (df["f4"] < 9.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 50.0).astype(int)
    out["c0__very_neg_f10"] = (df["f10"] < -6.0).astype(int)
    out["c0__low_f5"] = (df["f5"] < -35.0).astype(int)
    out["c0__low_f1"] = (df["f1"] < 42.0).astype(int)
    out["c0__high_f11_low_f4"] = ((df["f11"] > 56.0) & (df["f4"] < 10.0)).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.3).astype(int)
    out["c1__high_f4"] = (df["f4"] > 11.0).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.5).astype(int)
    out["c1__f10_nonneg_ish"] = (df["f10"] > -6.0).astype(int)
    out["c1__high_f5"] = (df["f5"] > -33.0).astype(int)
    out["c1__low_f11"] = (df["f11"] < 55.0).astype(int)
    out["c1__high_f1_high_f4"] = ((df["f1"] > 42.5) & (df["f4"] > 10.0)).astype(int)
    return out
