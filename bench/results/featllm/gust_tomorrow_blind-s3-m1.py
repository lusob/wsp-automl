import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_near_50_2"] = ((df["f10"] >= 50.15) & (df["f10"] <= 50.4)).astype(int)
    out["c1__f4_mid_low"] = ((df["f4"] < -32.0) & (df["f4"] > -40.0)).astype(int)
    out["c1__f5_flat"] = ((df["f5"] >= -16.02) & (df["f5"] <= -15.98)).astype(int)
    out["c1__f11_low_mid"] = ((df["f11"] < 53.0) & (df["f11"] > 47.0)).astype(int)
    out["c1__f3_very_low"] = (df["f3"] < -501.0).astype(int)
    out["c1__f13_not_extreme"] = ((df["f13"] > -36.8) & (df["f9"] < 46.0) & (df["f10"] >= 50.0) & (df["f10"] <= 50.5)).astype(int)
    # c0 evidence
    out["c0__f4_high"] = (df["f4"] > -31.5).astype(int)
    out["c0__f11_high"] = (df["f11"] > 53.6).astype(int)
    out["c0__f10_low"] = (df["f10"] < 49.0).astype(int)
    out["c0__f10_off_50"] = ((df["f10"] < 50.1) | (df["f10"] > 50.5)).astype(int)
    out["c0__f5_dev"] = ((df["f5"] < -16.03) & (df["f5"] > -17.0)).astype(int)
    out["c0__f8_low"] = (df["f8"] < 33.7).astype(int)
    out["c0__f14_extreme"] = ((df["f14"] < -35.0) | (df["f14"] > -26.5) & (df["f4"] > -38.0) & (df["f10"] != 50.2)).astype(int)
    return out
