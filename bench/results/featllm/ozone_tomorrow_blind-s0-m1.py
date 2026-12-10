import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > -3.4).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.4).astype(int)
    out["c0__f8_low"] = (df["f8"] < -39.0).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.7).astype(int)
    out["c0__f7_high"] = (df["f7"] > -27.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.5).astype(int)
    # c1 evidence
    out["c1__f10_low"] = (df["f10"] < -3.5).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.2).astype(int)
    out["c1__f8_high"] = (df["f8"] > -37.0).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f6_low"] = (df["f6"] < -31.45).astype(int)
    out["c1__f10_and_f9_low"] = ((df["f10"] < -3.5) & (df["f9"] < 8.6)).astype(int)
    return out
