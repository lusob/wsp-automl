import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 8.15).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.55).astype(int)
    out["c1__f8_low"] = (df["f8"] < -41.5).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f2_low"] = (df["f2"] < 49.0).astype(int)
    out["c1__f6_high"] = (df["f6"] > -32.4).astype(int)
    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.6).astype(int)
    out["c0__f5_low"] = (df["f5"] < -28.8).astype(int)
    out["c0__f8_high"] = (df["f8"] > -41.0).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.4).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.6).astype(int)
    out["c0__f6_low"] = (df["f6"] < -32.6).astype(int)
    out["c0__f9_high_f10_low"] = ((df["f9"] > 9.0) & (df["f10"] < 8.0)).astype(int)
    return out
