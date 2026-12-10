import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f13_low"] = (df["f13"] < -20.3).astype(int)
    out["c1__f5_low"] = ((df["f5"] < -16.3) & (df["f5"] > -18.5)).astype(int)
    out["c1__f2_low"] = (df["f2"] < 37.3).astype(int)
    out["c1__f13_very_low"] = (df["f13"] < -23).astype(int)
    out["c1__f2_low_f13_low"] = ((df["f2"] < 37.9) & (df["f13"] < -17.2)).astype(int)
    out["c1__f10_very_low"] = (df["f10"] < 45).astype(int)
    out["c1__f4_mid_f5_low"] = ((df["f4"] > -23) & (df["f5"] < -16.3)).astype(int)

    # c0 evidence
    out["c0__f13_baseline"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_baseline"] = (df["f5"] > -16.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 38.4).astype(int)
    out["c0__f4_very_low"] = (df["f4"] < -28).astype(int)
    out["c0__f11_high_f13_base"] = ((df["f11"] > 55.5) & (df["f13"] > -17.5)).astype(int)
    out["c0__f2_high_f5_base"] = ((df["f2"] > 38.2) & (df["f5"] > -16.0)).astype(int)

    return out
