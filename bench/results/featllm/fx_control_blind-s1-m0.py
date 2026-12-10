import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__low_f1"] = (f1 < 10.5).astype(int)
    out["c1__high_f3"] = (f3 > 47).astype(int)
    out["c1__very_neg_f4"] = (f4 < -41.5).astype(int)
    out["c1__low_f1_mid_f3"] = ((f1 < 10.5) & (f3 < 46)).astype(int)
    out["c1__low_f5_extreme_f4"] = ((f5 < 18.5) & (f4 < -40.5)).astype(int)
    out["c1__low_f1_low_f3"] = ((f1 < 12) & (f3 < 42) & (f2 > 15.5)).astype(int)

    # c0 evidence
    out["c0__high_f1_mid_f3"] = ((f1 >= 14) & (f3 < 47) & (f4 > -41)).astype(int)
    out["c0__high_f2"] = (f2 > 16.3).astype(int)
    out["c0__midf1_mid_f3"] = ((f1 > 10.5) & (f1 < 12) & (f3 < 46.5) & (f4 > -41)).astype(int)
    out["c0__mild_f4"] = (f4 > -34.5).astype(int)
    out["c0__high_f1_lowf5"] = ((f1 >= 14) & (f5 < 18.5)).astype(int)
    out["c0__high_f1_f6low_f3mid"] = ((f1 >= 14) & (f6 < 25) & (f3 > 43) & (f3 < 47)).astype(int)
    out["c0__low_f2_low_f3"] = ((f2 < 15) & (f3 < 44)).astype(int)

    return out
