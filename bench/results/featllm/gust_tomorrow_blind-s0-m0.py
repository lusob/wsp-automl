import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f1_mid_high"] = (df["f1"] >= 5.5).astype(int)
    out["c1__f13_low"] = (df["f13"] <= -33.5).astype(int)
    out["c1__f14_mid_band"] = ((df["f14"] <= -28.0) & (df["f14"] >= -36.5)).astype(int)
    out["c1__f2_mid"] = ((df["f2"] >= 36.3) & (df["f2"] <= 37.2)).astype(int)
    out["c1__f10_low"] = (df["f10"] <= 47.1).astype(int)
    out["c1__f1_and_f13"] = ((df["f1"] >= 5.5) & (df["f13"] <= -33.0)).astype(int)
    out["c1__f12_mid"] = ((df["f12"] >= -11.0) & (df["f12"] <= -8.0)).astype(int)

    # c0 evidence
    out["c0__f1_low"] = (df["f1"] < 5.5).astype(int)
    out["c0__f13_high"] = (df["f13"] > -32.5).astype(int)
    out["c0__f14_high"] = (df["f14"] > -27.0).astype(int)
    out["c0__f2_high"] = (df["f2"] >= 37.6).astype(int)
    out["c0__f10_high"] = (df["f10"] >= 52.5).astype(int)
    out["c0__f12_high"] = (df["f12"] > -7.5).astype(int)
    out["c0__f12_very_low"] = (df["f12"] < -11.5).astype(int)

    return out
