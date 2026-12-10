import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 7.9).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.86).astype(int)
    out["c1__f8_low"] = (df["f8"] < -42.0).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.8).astype(int)
    out["c1__f5_f10_combo"] = ((df["f5"] > -28.9) & (df["f10"] > 7.8)).astype(int)
    out["c1__f12_mid"] = ((df["f12"] > 9.0) & (df["f12"] < 17.0)).astype(int)
    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.0).astype(int)
    out["c0__f5_low"] = (df["f5"] < -28.95).astype(int)
    out["c0__f8_high"] = (df["f8"] > -39.5).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.6).astype(int)
    out["c0__f4_low"] = (df["f4"] < 11.0).astype(int)
    out["c0__f12_extreme"] = ((df["f12"] < 8.0) | (df["f12"] > 19.5)).astype(int)
    return out
