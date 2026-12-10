import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__high_f1"] = (f1 > 14.5).astype(int)
    out["c0__high_f8"] = (f8 > -6.2).astype(int)
    out["c0__low_f6"] = (f6 < 24.0).astype(int)
    out["c0__high_f1_and_f8"] = ((f1 > 12.9) & (f8 > -6.2)).astype(int)
    out["c0__high_f3_low_f2"] = ((f3 > 69) & (f2 < 16.5)).astype(int)
    out["c0__f5_mid"] = ((f5 >= 18.0) & (f5 <= 19.7)).astype(int)
    out["c0__f1_high_f6_low"] = ((f1 > 12.9) & (f6 < 24.0)).astype(int)

    # c1 evidence
    out["c1__low_f1"] = (f1 < 12.0).astype(int)
    out["c1__low_f8"] = (f8 < -7.0).astype(int)
    out["c1__high_f6"] = (f6 > 24.2).astype(int)
    out["c1__low_f3"] = (f3 < 60.0).astype(int)
    out["c1__f5_outlier"] = ((f5 < 18.0) | (f5 > 19.7)).astype(int)
    out["c1__high_f2_low_f1"] = ((f2 > 18.4) & (f1 < 14.0)).astype(int)
    out["c1__low_f1_low_f8"] = ((f1 < 12.5) & (f8 < -6.5)).astype(int)

    return out
