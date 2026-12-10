import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f1"] = (df["f1"] < 3.5).astype(int)
    out["c1__low_f13"] = (df["f13"] < -17.7).astype(int)
    out["c1__low_f5"] = (df["f5"] < -16.02).astype(int)
    out["c1__high_f12"] = (df["f12"] > -3.7).astype(int)
    out["c1__high_f10"] = (df["f10"] > 53.5).astype(int)
    out["c1__low_f13_and_f1"] = ((df["f13"] < -17.7) & (df["f1"] < 5)).astype(int)

    # c0 evidence
    out["c0__high_f1"] = (df["f1"] > 7.9).astype(int)
    out["c0__f13_near_max"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_max"] = (df["f5"] >= -15.995).astype(int)
    out["c0__very_neg_f4"] = (df["f4"] < -26.5).astype(int)
    out["c0__high_f11"] = (df["f11"] > 54.0).astype(int)
    out["c0__low_f12"] = (df["f12"] < -5.2).astype(int)
    out["c0__f5max_and_f1"] = ((df["f5"] >= -15.995) & (df["f1"] > 5)).astype(int)

    return out
