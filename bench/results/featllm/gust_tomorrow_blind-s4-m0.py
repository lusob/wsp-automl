import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f14_mid_low"] = ((df["f14"] < -30.0) & (df["f14"] > -47.0)).astype(int)
    out["c1__f2_below_37"] = (df["f2"] < 36.95).astype(int)
    out["c1__f1_low_mid"] = (df["f1"] < 11.0).astype(int)
    out["c1__f10_near_45_5"] = ((df["f10"] > 45.0) & (df["f10"] < 48.5)).astype(int)
    out["c1__f14_band_33_35"] = ((df["f14"] <= -32.0) & (df["f14"] >= -36.8)).astype(int)
    out["c1__f11_mid"] = ((df["f11"] > 48.5) & (df["f11"] < 53.6)).astype(int)

    # c0 evidence
    out["c0__f14_high"] = (df["f14"] > -30.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 37.0).astype(int)
    out["c0__f1_high"] = (df["f1"] > 12.0).astype(int)
    out["c0__f11_high"] = (df["f11"] > 54.0).astype(int)
    out["c0__f12_very_low_or_high"] = ((df["f12"] > -8.0) | (df["f12"] < -12.5)).astype(int)
    out["c0__f14_very_low"] = (df["f14"] < -48.0).astype(int)

    return out
