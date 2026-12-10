import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 8.35).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.9).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.7).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.25).astype(int)
    out["c1__f3_top"] = (df["f3"] > -24.0).astype(int)
    out["c1__f8_low"] = (df["f8"] < -45.0).astype(int)
    out["c1__f4_high"] = (df["f4"] > 18.0).astype(int)
    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.6).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.9).astype(int)
    out["c0__f5_low"] = (df["f5"] < -28.85).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.4).astype(int)
    out["c0__f6_low"] = (df["f6"] < -32.8).astype(int)
    out["c0__f4_low"] = (df["f4"] < 13.0).astype(int)
    out["c0__f8_high"] = (df["f8"] > -40.0).astype(int)
    return out
