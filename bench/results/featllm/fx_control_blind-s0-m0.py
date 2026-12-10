import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f3_high"] = (f3 > 47.2).astype(int)
    out["c1__f1_lowest"] = (f1 < 10.5).astype(int)
    out["c1__f6_low_f2_high"] = ((f6 < 25) & (f2 > 16.2)).astype(int)
    out["c1__f5_low_f3_high"] = ((f5 < 17.5) & (f3 > 42)).astype(int)
    out["c1__f1_top_f6_low"] = ((f1 > 15) & (f6 < 25)).astype(int)
    out["c1__f2_hi_f3_hi"] = ((f2 > 15.9) & (f3 > 45)).astype(int)

    # c0 evidence
    out["c0__f1_mid"] = ((f1 > 12) & (f1 < 13.5)).astype(int)
    out["c0__f6_low_f2_mid"] = ((f6 < 25) & (f2 < 15.95)).astype(int)
    out["c0__f4_low_f6_high"] = ((f4 < -41.5) & (f6 > 25) & (f3 < 47)).astype(int)
    out["c0__f4_high"] = (f4 > -38.4).astype(int)
    out["c0__f3_mid_f1_ge11"] = ((f3 > 43) & (f3 < 46) & (f1 > 11) & (f1 < 13)).astype(int)
    out["c0__f1_high_f6_high_f3_low"] = ((f1 > 15) & (f6 > 25) & (f3 < 47)).astype(int)

    return out
