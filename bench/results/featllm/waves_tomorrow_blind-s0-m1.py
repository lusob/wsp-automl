import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.0).astype(int)
    out["c0__low_f4"] = (df["f4"] < 10.0).astype(int)
    out["c0__neg_f10"] = (df["f10"] < -4.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.5).astype(int)
    out["c0__low_f5"] = (df["f5"] < -34.5).astype(int)
    out["c0__low_f1"] = (df["f1"] < 42.0).astype(int)
    out["c0__f2_high_and_f10_neg"] = ((df["f2"] > 49.0) & (df["f10"] < -2.0)).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.2).astype(int)
    out["c1__high_f4"] = (df["f4"] > 12.5).astype(int)
    out["c1__f10_nonneg"] = (df["f10"] > -1.0).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.7).astype(int)
    out["c1__high_f5"] = (df["f5"] > -32.8).astype(int)
    out["c1__high_f8"] = (df["f8"] > -39.0).astype(int)
    out["c1__f9_high_and_f4_high"] = ((df["f9"] > 8.3) & (df["f4"] > 11.0)).astype(int)
    return out
