import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f3, f4, f5, f9, f10, f2, f7, f8 = (df[c] for c in ["f1", "f3", "f4", "f5", "f9", "f10", "f2", "f7", "f8"])

    # c0 evidence
    out["c0__low_f4"] = (f4 < 19.5).astype(int)
    out["c0__very_low_f4"] = (f4 < 18.9).astype(int)
    out["c0__low_f1"] = (f1 <= 44.17).astype(int)
    out["c0__f3_high"] = (f3 >= -23.2).astype(int)
    out["c0__f9_high"] = (f9 >= 9.45).astype(int)
    out["c0__low_f1_low_f4"] = ((f1 <= 44.17) & (f4 < 19.75)).astype(int)
    out["c0__f8_mid_f9_high"] = ((f8 > -45.0) & (f8 < -40.0) & (f9 > 9.8)).astype(int)

    # c1 evidence
    out["c1__f9_low"] = (f9 < 9.0).astype(int)
    out["c1__high_f1"] = (f1 >= 44.18).astype(int)
    out["c1__f4_high"] = (f4 >= 19.75).astype(int)
    out["c1__f1_f4_high"] = ((f1 >= 44.18) & (f4 >= 19.7)).astype(int)
    out["c1__f2_high"] = (f2 > 45.25).astype(int)
    out["c1__f3_mid"] = ((f3 < -24) & (f3 > -31)).astype(int)
    out["c1__f10_mid_low"] = ((f10 > 3) & (f10 < 9.5)).astype(int)
    return out
