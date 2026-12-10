import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f13_low"] = (df["f13"] < -20).astype(int)
    out["c1__f6_low"] = (df["f6"] < 13.5).astype(int)
    out["c1__f3_very_low"] = (df["f3"] < -28).astype(int)
    out["c1__f5_low"] = (df["f5"] < -16.4).astype(int)
    out["c1__f10_low_f11_high"] = ((df["f10"] < 45) & (df["f11"] > 50.5)).astype(int)
    out["c1__f8_low_f11_high"] = ((df["f8"] < 33.6) & (df["f11"] > 54)).astype(int)

    # c0 evidence
    out["c0__f5_ceiling"] = (df["f5"] >= -16.0).astype(int)
    out["c0__f13_ceiling"] = (df["f13"] >= -17.5).astype(int)
    out["c0__f4_very_low"] = (df["f4"] < -28).astype(int)
    out["c0__f6_high"] = (df["f6"] > 19).astype(int)
    out["c0__f10_high"] = (df["f10"] > 50).astype(int)
    out["c0__f3_mid"] = ((df["f3"] > -24.5) & (df["f3"] < -21.5)).astype(int)

    return out
