import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > 55.0).astype(int)
    out["c0__f9_low"] = (df["f9"] < 41.0).astype(int)
    out["c0__f5_very_neg"] = ((df["f5"] < -17.0) & (df["f5"] > -20.0)).astype(int)
    out["c0__f1_mid"] = ((df["f1"] > 7.5) & (df["f1"] < 14.0)).astype(int)
    out["c0__f9_low_f10_high"] = ((df["f9"] < 44.0) & (df["f10"] > 50.0)).astype(int)
    out["c0__f1_mid_f12_neg"] = ((df["f1"] > 7.5) & (df["f1"] < 14.0) & (df["f12"] < -9.0)).astype(int)

    # c1 evidence
    out["c1__f9_high"] = (df["f9"] > 44.0).astype(int)
    out["c1__f1_extreme"] = ((df["f1"] < 7.0) | (df["f1"] > 15.0)).astype(int)
    out["c1__f10_not_high"] = (df["f10"] < 54.9).astype(int)
    out["c1__f5_flat"] = (df["f5"] > -16.2).astype(int)
    out["c1__f12_high"] = (df["f12"] > -9.0).astype(int)
    out["c1__f10_low"] = (df["f10"] < 48.5).astype(int)

    return out
