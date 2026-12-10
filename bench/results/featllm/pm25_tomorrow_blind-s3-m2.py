import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f5_high"] = (df["f5"] > -28.86).astype(int)
    out["c1__f10_high"] = (df["f10"] > 8.0).astype(int)
    out["c1__f4_high"] = (df["f4"] > 16.0).astype(int)
    out["c1__f5_f10_combo"] = ((df["f5"] > -29.0) & (df["f10"] > 7.9)).astype(int)
    out["c1__f8_low"] = (df["f8"] < -42.0).astype(int)
    out["c1__f12_mid"] = ((df["f12"] > 9.0) & (df["f12"] < 17.0) & (df["f10"] > 6.5)).astype(int)
    # c0 evidence
    out["c0__f5_low"] = (df["f5"] < -28.86).astype(int)
    out["c0__f10_low"] = (df["f10"] < 6.0).astype(int)
    out["c0__f4_low"] = (df["f4"] < 13.0).astype(int)
    out["c0__f12_high"] = (df["f12"] > 19.0).astype(int)
    out["c0__f8_high"] = (df["f8"] > -39.5).astype(int)
    out["c0__f9_high_f10_notmax"] = ((df["f9"] > 9.5) & (df["f10"] < 8.5)).astype(int)
    out["c0__f12_low_f10_low"] = ((df["f12"] < 8.0) & (df["f10"] < 6.0)).astype(int)
    return out
