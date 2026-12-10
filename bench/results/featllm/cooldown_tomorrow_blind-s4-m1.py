import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0: extreme / atypical values
    out["c0__f4_very_low"] = (df["f4"] < -40.5).astype(int)
    out["c0__f8_high"] = (df["f8"] > 35.3).astype(int)
    out["c0__f11_extreme"] = ((df["f11"] > 58) | (df["f11"] < 46)).astype(int)
    out["c0__f13_extreme"] = ((df["f13"] > -26) | (df["f13"] < -37)).astype(int)
    out["c0__f14_low"] = (df["f14"] < -18.3).astype(int)
    out["c0__f10_high"] = (df["f10"] > 54.5).astype(int)
    out["c0__f3_extreme"] = ((df["f3"] < -506) | (df["f3"] > -493.5)).astype(int)
    # c1: typical central ranges
    out["c1__f4_mid"] = ((df["f4"] > -39) & (df["f4"] < -30)).astype(int)
    out["c1__f8_mid"] = ((df["f8"] > 33.1) & (df["f8"] < 35.0)).astype(int)
    out["c1__f11_mid"] = ((df["f11"] > 47) & (df["f11"] < 57.5)).astype(int)
    out["c1__f14_mid"] = ((df["f14"] > -18) & (df["f14"] < -10)).astype(int)
    out["c1__f13_mid"] = ((df["f13"] > -36) & (df["f13"] < -27)).astype(int)
    out["c1__f10_not_high"] = (df["f10"] < 54).astype(int)
    out["c1__f3_mid"] = ((df["f3"] > -505) & (df["f3"] < -494)).astype(int)
    return out
