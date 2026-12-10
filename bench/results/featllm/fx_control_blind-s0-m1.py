import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f1_low"] = (f1 < 10.5).astype(int)
    out["c1__f1_14"] = ((f1 > 13.5) & (f1 < 15.0)).astype(int)
    out["c1__f3_high"] = (f3 > 47.0).astype(int)
    out["c1__f2_high"] = (f2 > 15.95).astype(int)
    out["c1__f6_low"] = (f6 < 25.0).astype(int)
    out["c1__f2_high_f6_low"] = ((f2 > 15.95) & (f6 < 25.0)).astype(int)
    out["c1__f3_high_f5_low"] = ((f3 > 45.0) & (f5 < 19.0)).astype(int)

    # c0 evidence
    out["c0__f1_11_or_12"] = ((f1 > 11.0) & (f1 < 13.0)).astype(int)
    out["c0__f3_low"] = (f3 < 44.5).astype(int)
    out["c0__f2_low"] = (f2 < 15.6).astype(int)
    out["c0__f6_high"] = (f6 > 25.0).astype(int)
    out["c0__f4_extreme"] = ((f4 > -37.0) | (f4 < -43.0)).astype(int)
    out["c0__f3_low_f6_high"] = ((f3 < 44.5) & (f6 > 25.0)).astype(int)
    out["c0__f5_mid_f3_low"] = ((f5 > 19.0) & (f5 < 22.0) & (f3 < 45.0)).astype(int)

    return out
