import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 8.1).astype(int)
    out["c1__f8_low"] = (df["f8"] < -41.5).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.5).astype(int)
    out["c1__f4_high"] = (df["f4"] > 17.5).astype(int)
    out["c1__f10_f8_combo"] = ((df["f10"] > 7.5) & (df["f8"] < -40.5)).astype(int)
    out["c1__f4_f5_combo"] = ((df["f4"] > 15.5) & (df["f5"] > -28.7)).astype(int)
    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.0).astype(int)
    out["c0__f10_very_low"] = (df["f10"] < 2.0).astype(int)
    out["c0__f8_high"] = (df["f8"] > -40.0).astype(int)
    out["c0__f5_low"] = (df["f5"] < -29.0).astype(int)
    out["c0__f4_low"] = (df["f4"] < 14.0).astype(int)
    out["c0__f11_high"] = (df["f11"] > 37.5).astype(int)
    return out
