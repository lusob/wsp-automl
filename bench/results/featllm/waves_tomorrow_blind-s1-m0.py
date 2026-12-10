import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__f10_very_neg"] = (df["f10"] < -5.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.6).astype(int)
    out["c0__f9_low"] = (df["f9"] < 8.1).astype(int)
    out["c0__f5_very_neg"] = (df["f5"] < -33.5).astype(int)
    out["c0__f11_high"] = (df["f11"] > 61.0).astype(int)
    out["c0__f2_high_f10_neg"] = ((df["f2"] > 49.5) & (df["f10"] < -3.0)).astype(int)
    out["c0__f4_low"] = (df["f4"] < 9.0).astype(int)
    # c1 evidence
    out["c1__f10_nonneg"] = (df["f10"] > -2.0).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.5).astype(int)
    out["c1__f9_high"] = (df["f9"] > 8.6).astype(int)
    out["c1__f5_mild"] = (df["f5"] > -32.0).astype(int)
    out["c1__f4_high"] = (df["f4"] > 14.0).astype(int)
    out["c1__f11_low"] = (df["f11"] < 55.5).astype(int)
    out["c1__f1_high"] = (df["f1"] > 43.6).astype(int)
    return out
