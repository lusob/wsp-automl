import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 rules
    out["c1__low_f9"] = (df["f9"] < 8.4).astype(int)
    out["c1__very_low_f9"] = (df["f9"] < 7.9).astype(int)
    out["c1__low_f4"] = (df["f4"] < 14.5).astype(int)
    out["c1__low_f6"] = (df["f6"] < -31.15).astype(int)
    out["c1__low_f7"] = (df["f7"] < -29.0).astype(int)
    out["c1__low_f9_and_low_f4"] = ((df["f9"] < 8.6) & (df["f4"] < 15.5)).astype(int)
    out["c1__low_f1_neg_f10"] = ((df["f1"] < 41.3) & (df["f10"] < -1.0) & (df["f9"] < 8.5)).astype(int)

    # c0 rules
    out["c0__high_f9"] = (df["f9"] > 8.6).astype(int)
    out["c0__high_f4"] = (df["f4"] > 15.8).astype(int)
    out["c0__high_f1"] = (df["f1"] > 41.4).astype(int)
    out["c0__high_f10"] = (df["f10"] > -0.8).astype(int)
    out["c0__high_f7"] = (df["f7"] > -27.0).astype(int)
    out["c0__high_f6"] = (df["f6"] > -31.0).astype(int)
    out["c0__high_f9_and_f4"] = ((df["f9"] > 8.4) & (df["f4"] > 15.0)).astype(int)

    return out
