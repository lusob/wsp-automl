import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f2_low"] = (df["f2"] < 37.1).astype(int)
    out["c1__f7_very_low"] = (df["f7"] < -40.6).astype(int)
    out["c1__f14_low"] = (df["f14"] < -29.4).astype(int)
    out["c1__f2_low_and_f14_low"] = ((df["f2"] < 37.1) & (df["f14"] < -28.4)).astype(int)
    out["c1__f10_low"] = (df["f10"] < 46.0).astype(int)
    out["c1__f9_mid_low"] = ((df["f9"] < 43.4) & (df["f7"] < -40.0)).astype(int)
    # c0 evidence
    out["c0__f2_high"] = (df["f2"] >= 37.2).astype(int)
    out["c0__f14_high"] = (df["f14"] > -28.0).astype(int)
    out["c0__f7_high"] = (df["f7"] > -39.6).astype(int)
    out["c0__f3_very_neg"] = (df["f3"] < -501.0).astype(int)
    out["c0__f9_high"] = (df["f9"] > 44.5).astype(int)
    out["c0__f10_high"] = (df["f10"] > 51.0).astype(int)
    return out
