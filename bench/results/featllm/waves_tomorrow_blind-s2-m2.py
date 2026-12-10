import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f2, f4, f7, f9, f10, f11, f5 = df["f2"], df["f4"], df["f7"], df["f9"], df["f10"], df["f11"], df["f5"]

    # c0 evidence
    out["c0__low_f9"] = (f9 < 8.1).astype(int)
    out["c0__low_f4"] = (f4 < 11.0).astype(int)
    out["c0__high_f2"] = (f2 > 49.8).astype(int)
    out["c0__very_neg_f10"] = (f10 < -10).astype(int)
    out["c0__high_f11_low_f4"] = ((f11 > 61.5) & (f4 < 12)).astype(int)
    out["c0__extreme_f7"] = ((f7 < -25.5) | (f7 > -21.0)).astype(int)

    # c1 evidence
    out["c1__high_f9"] = (f9 > 8.3).astype(int)
    out["c1__high_f4"] = (f4 > 13.0).astype(int)
    out["c1__low_f2"] = (f2 < 49.3).astype(int)
    out["c1__mid_f10_mid_f11"] = ((f10 > -3) & (f10 < 4) & (f11 < 61)).astype(int)
    out["c1__f5_high_f9_mid"] = ((f5 > -33.5) & (f9 > 8.2)).astype(int)
    out["c1__f4_f9_combo"] = ((f4 > 12) & (f9 > 8.0)).astype(int)

    return out
