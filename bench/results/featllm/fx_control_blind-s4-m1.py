import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # Evidence for c1
    out["c1__f1_max"] = (f1 >= 15.5).astype(int)
    out["c1__f5_high"] = (f5 >= 19.9).astype(int)
    out["c1__f2_high"] = ((f2 >= 16.4) & (f2 <= 17.5)).astype(int)
    out["c1__f6_low"] = (f6 < 25).astype(int)
    out["c1__f4_near_minus37"] = ((f4 > -38) & (f4 < -36.5)).astype(int)
    out["c1__f5_mid_f6_low"] = ((f5 >= 18.9) & (f6 < 25)).astype(int)

    # Evidence for c0
    out["c0__f5_low"] = (f5 < 18.5).astype(int)
    out["c0__f3_very_high"] = (f3 >= 48).astype(int)
    out["c0__f2_low"] = (f2 < 15.1).astype(int)
    out["c0__f6_high"] = (f6 > 25).astype(int)
    out["c0__f4_outlier_high"] = (f4 > -33).astype(int)
    out["c0__f6_high_f5_not_high"] = ((f6 > 25) & (f5 < 19.9)).astype(int)
    out["c0__f1_mid_f2_moderate"] = ((f1 > 12) & (f1 < 15) & (f2 < 16.3)).astype(int)

    return out
