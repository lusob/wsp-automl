import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__low_f1"] = (df["f1"] < 9).astype(int)
    out["c0__very_low_f1"] = (df["f1"] < 2).astype(int)
    out["c0__low_f2"] = (df["f2"] < 37.1).astype(int)
    out["c0__low_f12"] = (df["f12"] < -8.3).astype(int)
    out["c0__f6_not_high"] = (df["f6"] < 16.5).astype(int)
    out["c0__f13_mid_low"] = (df["f13"] < -31.5).astype(int)
    out["c0__low_f1_and_low_f12"] = ((df["f1"] < 9) & (df["f12"] < -8.3)).astype(int)
    out["c0__low_f1_and_f6"] = ((df["f1"] < 9) & (df["f6"] < 16.5)).astype(int)

    # c1 evidence
    out["c1__high_f1"] = (df["f1"] > 9).astype(int)
    out["c1__f6_high"] = (df["f6"] > 16.5).astype(int)
    out["c1__high_f2"] = (df["f2"] > 37.15).astype(int)
    out["c1__f12_high"] = (df["f12"] > -8).astype(int)
    out["c1__f13_high"] = (df["f13"] > -31).astype(int)
    out["c1__high_f9"] = (df["f9"] > 44).astype(int)
    out["c1__low_f10"] = (df["f10"] < 47).astype(int)
    return out
