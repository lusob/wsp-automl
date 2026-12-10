import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f4_low"] = (df["f4"] <= -32.0).astype(int)
    out["c1__f5_near_m16"] = (df["f5"] >= -16.1).astype(int)
    out["c1__f8_high"] = (df["f8"] >= 33.9).astype(int)
    out["c1__f10_mid"] = ((df["f10"] >= 49.5) & (df["f10"] <= 51.0)).astype(int)
    out["c1__f11_mid"] = ((df["f11"] > 47.0) & (df["f11"] < 54.0)).astype(int)
    out["c1__f3_low"] = (df["f3"] < -499.0).astype(int)
    out["c1__f4_low_f5_flat"] = ((df["f4"] <= -33.0) & (df["f5"] >= -16.05)).astype(int)

    # c0 evidence
    out["c0__f4_high"] = (df["f4"] > -32.0).astype(int)
    out["c0__f5_low"] = (df["f5"] < -16.2).astype(int)
    out["c0__f8_low"] = (df["f8"] < 33.8).astype(int)
    out["c0__f10_low"] = (df["f10"] < 46.0).astype(int)
    out["c0__f11_high"] = (df["f11"] > 54.5).astype(int)
    out["c0__f3_high"] = (df["f3"] > -493.5).astype(int)
    out["c0__f10_off_mid"] = ((df["f10"] < 49.5) | (df["f10"] > 51.0)).astype(int)

    return out
