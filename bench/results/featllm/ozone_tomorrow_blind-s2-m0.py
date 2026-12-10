import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -5.3).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.0).astype(int)
    out["c1__f4_low"] = (df["f4"] < 10.0).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f6_low"] = (df["f6"] < -31.65).astype(int)
    out["c1__f7_low"] = (df["f7"] < -28.3).astype(int)
    out["c1__f1_low_f10_neg"] = ((df["f1"] < 40.4) & (df["f10"] < -4.0)).astype(int)
    # c0 evidence
    out["c0__f10_positive"] = (df["f10"] > -0.5).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.25).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.75).astype(int)
    out["c0__f7_high"] = (df["f7"] > -27.0).astype(int)
    out["c0__f6_high"] = (df["f6"] > -30.9).astype(int)
    out["c0__f4_high_f9_high"] = ((df["f4"] > 14.0) & (df["f9"] > 8.6)).astype(int)
    out["c0__f10_mid_f1_mid"] = ((df["f10"] > -3.6) & (df["f1"] > 40.4)).astype(int)
    return out
