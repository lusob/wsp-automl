import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f5_high"] = (df["f5"] > -28.86).astype(int)
    out["c1__f10_high"] = (df["f10"] >= 8.0).astype(int)
    out["c1__f8_low"] = (df["f8"] < -41.0).astype(int)
    out["c1__f4_high_f10_high"] = ((df["f4"] > 14.0) & (df["f10"] > 8.0)).astype(int)
    out["c1__f5_f10_combo"] = ((df["f5"] > -28.9) & (df["f10"] > 6.5)).astype(int)
    out["c1__f2_low_f10_ok"] = ((df["f2"] < 49.0) & (df["f10"] > 6.5)).astype(int)
    # c0 evidence
    out["c0__f5_low"] = (df["f5"] < -28.86).astype(int)
    out["c0__f10_low"] = (df["f10"] < 7.9).astype(int)
    out["c0__f10_very_low"] = (df["f10"] < 5.5).astype(int)
    out["c0__f4_low"] = (df["f4"] < 12.0).astype(int)
    out["c0__f8_high"] = (df["f8"] > -39.5).astype(int)
    out["c0__f2_high_f5_low"] = ((df["f2"] > 49.5) & (df["f5"] < -28.8)).astype(int)
    return out
