import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__f10_very_low"] = (df["f10"] < 5).astype(int)
    out["c0__f10_mid_low"] = ((df["f10"] >= 5) & (df["f10"] < 8)).astype(int)
    out["c0__f7_low"] = (df["f7"] < -25.0).astype(int)
    out["c0__f1_low"] = (df["f1"] < 44.08).astype(int)
    out["c0__f6_very_low"] = (df["f6"] < -33.2).astype(int)
    out["c0__f5_low"] = (df["f5"] < -31.0).astype(int)
    out["c0__f3_min_and_f10_low"] = ((df["f3"] <= -32.9) & (df["f10"] < 9)).astype(int)
    # c1 evidence
    out["c1__f10_max"] = (df["f10"] >= 10.1).astype(int)
    out["c1__f7_high"] = (df["f7"] > -24.6).astype(int)
    out["c1__f1_high"] = (df["f1"] >= 44.1).astype(int)
    out["c1__f6_mid"] = ((df["f6"] > -33.1) & (df["f6"] < -31.5)).astype(int)
    out["c1__f5_high"] = (df["f5"] > -29.5).astype(int)
    out["c1__f10_high_f7_high"] = ((df["f10"] > 8.5) & (df["f7"] > -24.5)).astype(int)
    return out
