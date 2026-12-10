import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 rules
    out["c1__f1_low"] = (df["f1"] < 41.0).astype(int)
    out["c1__f10_very_neg"] = (df["f10"] < -3.5).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.6).astype(int)
    out["c1__f7_low"] = (df["f7"] < -28.3).astype(int)
    out["c1__f6_low"] = (df["f6"] < -31.5).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.5).astype(int)
    out["c1__f1_low_and_f9_low"] = ((df["f1"] < 41.0) & (df["f9"] < 8.7)).astype(int)

    # c0 rules
    out["c0__f1_high"] = (df["f1"] >= 41.0).astype(int)
    out["c0__f10_near_zero_or_pos"] = (df["f10"] > -2.5).astype(int)
    out["c0__f9_high"] = (df["f9"] >= 8.75).astype(int)
    out["c0__f7_high"] = (df["f7"] > -28.0).astype(int)
    out["c0__f6_high"] = (df["f6"] > -31.2).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.0).astype(int)
    out["c0__f10_pos_f9_high"] = ((df["f10"] > -1.0) & (df["f9"] > 8.8)).astype(int)

    return out
