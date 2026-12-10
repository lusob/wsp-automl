import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -5.5).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.0).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.35).astype(int)
    out["c1__f4_low"] = (df["f4"] < 13.0).astype(int)
    out["c1__f1_low_and_f10_low"] = ((df["f1"] < 40.5) & (df["f10"] < -4.0)).astype(int)
    out["c1__f5_high"] = (df["f5"] > -30.0).astype(int)
    out["c1__f6_low_f9_low"] = ((df["f6"] < -31.6) & (df["f9"] < 8.7)).astype(int)
    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > -2.0).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.0).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.75).astype(int)
    out["c0__f4_high_f9_high"] = ((df["f4"] > 14.0) & (df["f9"] > 8.7)).astype(int)
    out["c0__f5_low"] = (df["f5"] < -32.0).astype(int)
    out["c0__f6_high"] = (df["f6"] > -30.9).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.4).astype(int)
    return out
