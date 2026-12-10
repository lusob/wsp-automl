import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -5).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.4).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.15).astype(int)
    out["c1__f7_low"] = (df["f7"] < -28.5).astype(int)
    out["c1__f6_low"] = (df["f6"] < -31.6).astype(int)
    out["c1__f9_low_and_f10_low"] = ((df["f9"] < 8.6) & (df["f10"] < -3.5)).astype(int)

    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > -2.5).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.7).astype(int)
    out["c0__f1_high"] = (df["f1"] > 40.8).astype(int)
    out["c0__f7_high"] = (df["f7"] > -27.0).astype(int)
    out["c0__f6_high"] = (df["f6"] > -30.8).astype(int)
    out["c0__f9_high_and_f1_high"] = ((df["f9"] > 8.9) & (df["f1"] > 40.4)).astype(int)

    return out
