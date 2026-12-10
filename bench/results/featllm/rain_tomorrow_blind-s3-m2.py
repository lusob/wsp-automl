import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__low_f2"] = (df["f2"] < 37.0).astype(int)
    out["c1__very_neg_f3"] = (df["f3"] < -27.0).astype(int)
    out["c1__neg_f5"] = (df["f5"] < -17.0).astype(int)
    out["c1__low_f8"] = (df["f8"] < 33.5).astype(int)
    out["c1__low_f10"] = (df["f10"] < 45.0).astype(int)
    out["c1__neg_f13"] = (df["f13"] < -20.0).astype(int)
    out["c1__neg_f1"] = (df["f1"] < -3.0).astype(int)
    # c0 evidence
    out["c0__high_f2"] = (df["f2"] > 37.5).astype(int)
    out["c0__f13_baseline"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_baseline"] = (df["f5"] > -16.0).astype(int)
    out["c0__very_neg_f7"] = (df["f7"] < -41.0).astype(int)
    out["c0__neg_f4"] = (df["f4"] < -28.0).astype(int)
    out["c0__mid_f3"] = ((df["f3"] > -26.0) & (df["f3"] < -21.5)).astype(int)
    out["c0__f10_mid"] = ((df["f10"] >= 47.0) & (df["f10"] <= 52.0)).astype(int)
    return out
