import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f2"] = (df["f2"] < 36.65).astype(int)
    out["c1__very_low_f14"] = (df["f14"] < -33.0).astype(int)
    out["c1__low_f13"] = (df["f13"] < -33.3).astype(int)
    out["c1__low_f2_and_low_f14"] = ((df["f2"] < 36.75) & (df["f14"] < -32.0)).astype(int)
    out["c1__extreme_f9"] = ((df["f9"] > 46.0) | (df["f9"] < 38.0)).astype(int)
    out["c1__midlow_f11_low_f14"] = ((df["f11"] < 52.0) & (df["f14"] < -32.5)).astype(int)
    out["c1__f13_f14_both_low"] = ((df["f13"] < -33.0) & (df["f14"] < -30.5)).astype(int)

    # c0 evidence
    out["c0__high_f2"] = (df["f2"] > 37.05).astype(int)
    out["c0__high_f14"] = (df["f14"] > -30.0).astype(int)
    out["c0__high_f13"] = (df["f13"] > -31.0).astype(int)
    out["c0__high_f11"] = (df["f11"] > 54.0).astype(int)
    out["c0__high_f2_high_f14"] = ((df["f2"] > 36.9) & (df["f14"] > -31.0)).astype(int)
    out["c0__mid_f9_high_f14"] = ((df["f9"].between(38.0, 46.0)) & (df["f14"] > -32.0)).astype(int)
    out["c0__low_f3"] = (df["f3"] < -500.0).astype(int)

    return out
