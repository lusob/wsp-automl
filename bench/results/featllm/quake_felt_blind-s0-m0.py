import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__high_f8"] = (df["f8"] > -5.5).astype(int)
    out["c0__high_f3"] = (df["f3"] > 71.0).astype(int)
    out["c0__high_f6"] = (df["f6"] > 26.5).astype(int)
    out["c0__f1_mid_high"] = ((df["f1"] > 13.1) & (df["f1"] < 19.0)).astype(int)
    out["c0__low_f2_high_f3"] = ((df["f2"] < 16.8) & (df["f3"] > 66.5) & (df["f5"] > 18.0)).astype(int)
    out["c0__high_f8_low_f4"] = ((df["f8"] > -5.0) & (df["f4"] < -41.0)).astype(int)
    # c1 evidence
    out["c1__low_f8"] = (df["f8"] < -6.5).astype(int)
    out["c1__low_f3"] = (df["f3"] < 63.0).astype(int)
    out["c1__low_f1"] = (df["f1"] < 11.3).astype(int)
    out["c1__f6_low"] = (df["f6"] < 24.0).astype(int) & (df["f8"] < -5.0).astype(int)
    out["c1__high_f2_low_f8"] = ((df["f2"] > 17.5) & (df["f8"] < -5.5)).astype(int)
    out["c1__f4_high"] = (df["f4"] > -40.0).astype(int)
    return out
