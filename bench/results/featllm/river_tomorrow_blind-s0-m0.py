import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__f6_high"] = (df["f6"] > -32.0).astype(int)
    out["c0__f8_near_41p7"] = ((df["f8"] > -42.0) & (df["f8"] < -41.0)).astype(int)
    out["c0__f9_mid"] = ((df["f9"] > 9.6) & (df["f9"] < 9.83)).astype(int)
    out["c0__f3_mid"] = ((df["f3"] > -28.1) & (df["f3"] < -25.0)).astype(int)
    out["c0__f6_high_f2_base"] = ((df["f6"] > -32.2) & (df["f2"] < 44.9)).astype(int)
    out["c0__f8_mid_f6_high"] = ((df["f8"] > -46.0) & (df["f6"] > -32.2)).astype(int)
    # c1 evidence
    out["c1__f6_low"] = (df["f6"] < -32.2).astype(int)
    out["c1__f9_max"] = (df["f9"] >= 9.853).astype(int)
    out["c1__f8_very_low"] = (df["f8"] < -46.5).astype(int)
    out["c1__f10_reduced"] = (df["f10"] < 10.0).astype(int)
    out["c1__f3_extreme"] = ((df["f3"] <= -30.0) | (df["f3"] >= -24.0)).astype(int)
    out["c1__f9_low"] = (df["f9"] < 7.95).astype(int)
    out["c1__f2_elevated"] = (df["f2"] > 45.5).astype(int)
    return out
