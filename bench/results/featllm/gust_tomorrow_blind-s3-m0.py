import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f4_high"] = (df["f4"] > -31.5).astype(int)
    out["c0__f8_low"] = (df["f8"] < 33.5).astype(int)
    out["c0__f11_high"] = (df["f11"] > 54.5).astype(int)
    out["c0__f10_low"] = (df["f10"] < 45.5).astype(int)
    out["c0__f5_very_low"] = (df["f5"] < -16.2).astype(int)
    out["c0__f14_very_low"] = (df["f14"] < -34.0).astype(int)

    # c1 evidence
    out["c1__f5_near_max"] = (df["f5"] >= -16.02).astype(int)
    out["c1__f4_mid"] = ((df["f4"] <= -32.3) & (df["f4"] >= -40.0)).astype(int)
    out["c1__f8_high"] = (df["f8"] > 34.0).astype(int)
    out["c1__f10_mid"] = ((df["f10"] >= 47.5) & (df["f10"] <= 54.0)).astype(int)
    out["c1__f11_lowmid"] = (df["f11"] < 54.0).astype(int)
    out["c1__combo_f5_f8"] = ((df["f5"] >= -16.02) & (df["f8"] > 34.0) & (df["f11"] < 54.0)).astype(int)

    return out
