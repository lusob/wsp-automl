import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # Evidence for c1
    out["c1__f1_lowest"] = (f1 < 10.5).fillna(False).astype(int)
    out["c1__f2_high"] = (f2 > 16.2).fillna(False).astype(int)
    out["c1__f3_high"] = (f3 > 47.0).fillna(False).astype(int)
    out["c1__f6_low"] = (f6 < 25).fillna(False).astype(int)
    out["c1__f3_high_f5_low"] = ((f3 > 45) & (f5 < 19)).fillna(False).astype(int)
    out["c1__f2_high_f6_low"] = ((f2 > 15.9) & (f6 < 25)).fillna(False).astype(int)

    # Evidence for c0
    out["c0__f1_11"] = ((f1 > 10.5) & (f1 < 12.0)).fillna(False).astype(int)
    out["c0__f3_low"] = (f3 < 42.5).fillna(False).astype(int)
    out["c0__f2_low"] = (f2 < 15.3).fillna(False).astype(int)
    out["c0__f5_high"] = (f5 > 21.0).fillna(False).astype(int)
    out["c0__f6_high_f3_low"] = ((f6 > 25) & (f3 < 45)).fillna(False).astype(int)
    out["c0__f4_extreme"] = ((f4 > -37) | (f4 < -43.5)).fillna(False).astype(int)

    return out
