import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 7.6).astype(int)
    out["c0__neg_f10"] = (df["f10"] < -4.0).astype(int)
    out["c0__low_f4"] = (df["f4"] < 8.5).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.7).astype(int)
    out["c0__low_f1"] = (df["f1"] < 42.0).astype(int)
    out["c0__low_f5"] = (df["f5"] < -34.5).astype(int)
    out["c0__f9_mid_f10_neg"] = ((df["f9"] < 8.25) & (df["f10"] < -1.9)).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.35).astype(int)
    out["c1__f10_nonneg"] = (df["f10"] > -1.0).astype(int)
    out["c1__high_f4"] = (df["f4"] > 12.5).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.7).astype(int)
    out["c1__high_f1"] = (df["f1"] > 43.3).astype(int)
    out["c1__high_f5"] = (df["f5"] > -32.0).astype(int)
    out["c1__f4_f10_combo"] = ((df["f4"] > 9.7) & (df["f10"] > -4.0)).astype(int)
    return out
