import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4 = df["f1"], df["f2"], df["f3"], df["f4"]
    f5, f6, f7, f8 = df["f5"], df["f6"], df["f7"], df["f8"]

    # Evidence for c0 (minority class)
    out["c0__high_f1"] = (f1 > 16.5).astype(int)
    out["c0__f1_mid_high"] = (f1 > 12.9).astype(int)
    out["c0__f8_near_zero"] = (f8 > -6.2).astype(int)
    out["c0__low_f6"] = (f6 < 24.1).astype(int)
    out["c0__high_f5"] = (f5 > 18.0).astype(int)
    out["c0__f1_high_f6_low"] = ((f1 > 12.9) & (f6 < 24.1) & (f8 > -6.2)).astype(int)
    out["c0__f3_high_f2_low"] = ((f3 > 69.5) & (f2 < 16.5) & (f1 > 12.5)).astype(int)
    out["c0__f7_high_f8_high"] = ((f7 > -33.0) & (f8 > -6.2) & (f1 > 12.5)).astype(int)

    # Evidence for c1 (majority class)
    out["c1__low_f1"] = (f1 < 12.5).astype(int)
    out["c1__very_neg_f8"] = (f8 < -7.0).astype(int)
    out["c1__low_f3"] = (f3 < 64.0).astype(int)
    out["c1__high_f6"] = (f6 > 24.3).astype(int)
    out["c1__low_f5"] = (f5 < 17.0).astype(int)
    out["c1__high_f2_low_f1"] = ((f2 > 17.5) & (f1 < 16.0)).astype(int)
    out["c1__neg_f4_low_f1"] = ((f4 < -45.0) & (f1 < 15.0)).astype(int)
    out["c1__low_f7"] = (f7 < -33.5).astype(int)

    return out
