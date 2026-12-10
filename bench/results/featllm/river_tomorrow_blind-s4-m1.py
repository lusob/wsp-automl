import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 rules
    out["c0__low_f1"] = (df["f1"] < 44.16).astype(int)
    out["c0__low_f4"] = (df["f4"] < 19.5).astype(int)
    out["c0__low_f5_flat_f2"] = ((df["f5"] < -28.9) & (df["f2"] < 45.0)).astype(int)
    out["c0__high_f9_low_f1"] = ((df["f9"] >= 9.8) & (df["f1"] < 44.18)).astype(int)
    out["c0__high_f3_low_f4"] = ((df["f3"] >= -25.6) & (df["f4"] < 19.72)).astype(int)
    out["c0__very_low_f1"] = (df["f1"] < 44.0).astype(int)
    # c1 rules
    out["c1__high_f1"] = (df["f1"] >= 44.18).astype(int)
    out["c1__high_f4"] = (df["f4"] >= 19.75).astype(int)
    out["c1__low_f9"] = (df["f9"] < 9.5).astype(int)
    out["c1__high_f2"] = (df["f2"] > 45.2).astype(int)
    out["c1__low_f3"] = (df["f3"] <= -30.5).astype(int)
    out["c1__high_f7_high_f1"] = ((df["f7"] > -23.5) & (df["f1"] >= 44.18)).astype(int)
    return out
