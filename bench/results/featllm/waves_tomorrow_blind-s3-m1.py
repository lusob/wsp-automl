import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__low_f9"] = (df["f9"] < 8.0).astype(int)
    out["c0__low_f4"] = (df["f4"] < 9.0).astype(int)
    out["c0__very_neg_f5"] = (df["f5"] < -33.5).astype(int)
    out["c0__low_f1"] = (df["f1"] < 42.4).astype(int)
    out["c0__very_neg_f10"] = (df["f10"] < -8.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 50.5).astype(int)
    out["c0__very_neg_f7"] = (df["f7"] < -25.0).astype(int)
    out["c0__low_f9_and_f4"] = ((df["f9"] < 8.1) & (df["f4"] < 12.0)).astype(int)

    # c1 evidence
    out["c1__high_f9"] = (df["f9"] > 8.4).astype(int)
    out["c1__high_f4"] = (df["f4"] > 13.0).astype(int)
    out["c1__mild_f5"] = (df["f5"] > -32.0).astype(int)
    out["c1__high_f1"] = (df["f1"] > 43.6).astype(int)
    out["c1__mild_f7"] = (df["f7"] > -23.0).astype(int)
    out["c1__pos_f10"] = (df["f10"] > 0.5).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.0).astype(int)
    out["c1__f9_f4_combo"] = ((df["f9"] > 8.2) & (df["f4"] > 10.5)).astype(int)

    return out
