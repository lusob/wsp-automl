import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.0).astype(int)
    out["c0__low_f4"] = (df["f4"] < 10.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 50.3).astype(int)
    out["c0__very_neg_f10"] = (df["f10"] < -10).astype(int)
    out["c0__lowish_f9_neg_f10"] = ((df["f9"] < 8.3) & (df["f10"] < -3)).astype(int)
    out["c0__low_f1"] = (df["f1"] < 41.6).astype(int)
    out["c0__low_f9_high_f11"] = ((df["f9"] < 8.1) & (df["f11"] > 60)).astype(int)
    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.5).astype(int)
    out["c1__high_f4"] = (df["f4"] > 13.0).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.7).astype(int)
    out["c1__pos_f10_high_f9"] = ((df["f10"] > 1) & (df["f9"] > 8.3)).astype(int)
    out["c1__mid_f7"] = ((df["f7"] > -24.0) & (df["f7"] < -22.0)).astype(int)
    out["c1__f9_and_f4"] = ((df["f9"] >= 8.3) & (df["f4"] >= 12)).astype(int)
    return out
