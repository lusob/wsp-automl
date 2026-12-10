import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f6"] = (df["f6"] <= 13.0).astype(int)
    out["c1__very_neg_f13"] = (df["f13"] <= -20.0).astype(int)
    out["c1__f5_below_neg16_1"] = (df["f5"] < -16.1).astype(int)
    out["c1__very_neg_f3"] = (df["f3"] <= -29.0).astype(int)
    out["c1__high_f1"] = (df["f1"] >= 7.8).astype(int)
    out["c1__low_f6_and_neg_f13"] = ((df["f6"] <= 16.0) & (df["f13"] <= -19.5)).astype(int)

    # c0 evidence
    out["c0__high_f6"] = (df["f6"] >= 19.0).astype(int)
    out["c0__f5_at_ceiling"] = (df["f5"] >= -16.0).astype(int)
    out["c0__f13_at_ceiling"] = (df["f13"] >= -17.0).astype(int)
    out["c0__very_neg_f4"] = (df["f4"] <= -28.0).astype(int)
    out["c0__high_f2_and_f5_ceiling"] = ((df["f2"] >= 38.0) & (df["f5"] >= -16.0)).astype(int)
    out["c0__mid_f6_mid_f13"] = ((df["f6"] >= 14.0) & (df["f13"] > -20.0)).astype(int)

    return out
