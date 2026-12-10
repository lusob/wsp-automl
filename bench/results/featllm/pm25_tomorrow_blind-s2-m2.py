import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 7.7).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.7).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.8).astype(int)
    out["c1__f8_very_low"] = (df["f8"] < -45).astype(int)
    out["c1__f10_and_f5"] = ((df["f10"] > 8.4) & (df["f5"] > -28.9)).astype(int)
    out["c1__f4_high_f10_high"] = ((df["f4"] > 17.5) & (df["f10"] > 8.0)).astype(int)

    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.6).astype(int)
    out["c0__f5_low"] = (df["f5"] < -28.8).astype(int)
    out["c0__f9_high"] = (df["f9"] > 9.3).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.5).astype(int)
    out["c0__f4_low"] = (df["f4"] < 10).astype(int)
    out["c0__f9_high_f10_mid"] = ((df["f9"] > 8.4) & (df["f10"] < 8.5)).astype(int)
    out["c0__f5_low_f10_low"] = ((df["f5"] < -28.8) & (df["f10"] < 8.0)).astype(int)

    return out
