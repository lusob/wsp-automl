import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -4.0).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.5).astype(int)
    out["c1__f8_high"] = (df["f8"] > -36.0).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.0).astype(int)
    out["c1__f1_low_and_f10_low"] = ((df["f1"] < 41.0) & (df["f10"] < -3.5)).astype(int)
    out["c1__f8_high_and_f10_neg"] = ((df["f8"] > -38.0) & (df["f10"] < -1.0)).astype(int)

    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > -2.5).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.4).astype(int)
    out["c0__f8_very_low"] = (df["f8"] < -38.5).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.7).astype(int)
    out["c0__f7_high"] = (df["f7"] > -27.0).astype(int)
    out["c0__f8_low_and_f9_high"] = ((df["f8"] < -38.0) & (df["f9"] > 8.5)).astype(int)

    return out
