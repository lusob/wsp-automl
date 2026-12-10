import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f13_saturated"] = (df["f13"] >= -17.0).astype(int)
    out["c0__f5_saturated"] = (df["f5"] >= -16.02).astype(int)
    out["c0__f9_high"] = (df["f9"] >= 463.5).astype(int)
    out["c0__f10_mid_high"] = ((df["f10"] >= 50.0) & (df["f10"] <= 54.0)).astype(int)
    out["c0__f4_very_low"] = (df["f4"] <= -24.5).astype(int) & (df["f13"] >= -17.5).astype(int)
    out["c0__f13_and_f5_sat"] = ((df["f13"] >= -17.5) & (df["f5"] >= -16.02)).astype(int)

    # c1 evidence
    out["c1__f13_low"] = (df["f13"] <= -19.5).astype(int)
    out["c1__f5_low"] = (df["f5"] <= -16.3).astype(int)
    out["c1__f10_low"] = (df["f10"] <= 47.5).astype(int)
    out["c1__f9_low"] = (df["f9"] <= 460.2).astype(int)
    out["c1__f3_low_f13_low"] = ((df["f3"] <= -22.0) & (df["f13"] <= -18.0)).astype(int)
    out["c1__f13_very_low"] = (df["f13"] <= -24.0).astype(int)

    return out
