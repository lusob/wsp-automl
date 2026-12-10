import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -5.5).astype(int)
    out["c1__f10_low"] = (df["f10"] < -3.0).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.15).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f7_low"] = (df["f7"] < -28.0).astype(int)
    out["c1__f6_low"] = (df["f6"] < -31.6).astype(int)
    out["c1__f1_f10_low"] = ((df["f1"] < 40.8) & (df["f10"] < -3.5)).astype(int)
    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > -1.5).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.5).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.95).astype(int)
    out["c0__f7_high"] = (df["f7"] > -27.0).astype(int)
    out["c0__f6_high"] = (df["f6"] > -30.85).astype(int)
    out["c0__f4_high_f9_high"] = ((df["f4"] > 16.0) & (df["f9"] > 8.7)).astype(int)
    out["c0__f10_mid_f9"] = ((df["f10"] > -5.0) & (df["f9"] > 8.6)).astype(int)
    return out
