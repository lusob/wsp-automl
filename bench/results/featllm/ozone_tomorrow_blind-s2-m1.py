import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__low_f9"] = (df["f9"] < 8.5).astype(int)
    out["c1__low_f1"] = (df["f1"] < 40.0).astype(int)
    out["c1__very_neg_f10"] = (df["f10"] < -5.5).astype(int)
    out["c1__low_f4"] = (df["f4"] < 13.0).astype(int)
    out["c1__low_f6"] = (df["f6"] < -31.6).astype(int)
    out["c1__low_f9_and_f10_neg"] = ((df["f9"] < 8.7) & (df["f10"] < -3.0)).astype(int)
    out["c1__low_f7"] = (df["f7"] < -28.3).astype(int)
    # c0 evidence
    out["c0__high_f9"] = (df["f9"] > 8.75).astype(int)
    out["c0__high_f10"] = (df["f10"] > -2.0).astype(int)
    out["c0__high_f1"] = (df["f1"] > 41.25).astype(int)
    out["c0__high_f7"] = (df["f7"] > -27.0).astype(int)
    out["c0__high_f6"] = (df["f6"] > -30.8).astype(int)
    out["c0__high_f4_high_f9"] = ((df["f4"] > 16.0) & (df["f9"] > 8.7)).astype(int)
    out["c0__low_f8"] = (df["f8"] < -40.3).astype(int)
    return out
