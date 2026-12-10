import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 rules
    out["c1__low_f10"] = (df["f10"] < -3.4).astype(int)
    out["c1__low_f1"] = (df["f1"] < 40.6).astype(int)
    out["c1__low_f9"] = (df["f9"] < 8.6).astype(int)
    out["c1__low_f7"] = (df["f7"] < -28.2).astype(int)
    out["c1__low_f1_and_neg_f10"] = ((df["f1"] < 41.0) & (df["f10"] < -1.0)).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.0).astype(int)
    out["c1__low_f6"] = (df["f6"] < -31.8).astype(int)
    # c0 rules
    out["c0__pos_f10"] = (df["f10"] > -1.0).astype(int)
    out["c0__high_f1"] = (df["f1"] > 41.1).astype(int)
    out["c0__high_f9"] = (df["f9"] > 8.8).astype(int)
    out["c0__high_f7"] = (df["f7"] > -27.0).astype(int)
    out["c0__high_f9_and_f10"] = ((df["f9"] > 8.6) & (df["f10"] > -3.4)).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.3).astype(int)
    return out
