import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__low_f1"] = (f1 < 10.5).astype(int)
    out["c1__high_f3"] = (f3 > 47).astype(int)
    out["c1__very_low_f4"] = (f4 < -41.5).astype(int)
    out["c1__low_f1_mid_f2"] = ((f1 < 10.5) & (f2 > 15.5) & (f2 < 16.5)).astype(int)
    out["c1__high_f3_low_f4"] = ((f3 > 46) & (f4 < -40.5)).astype(int)
    out["c1__f6_low_high_f1"] = ((f6 < 25) & (f1 > 15)).astype(int)

    # c0 evidence
    out["c0__f1_14"] = ((f1 > 13.5) & (f1 < 15)).astype(int)
    out["c0__high_f2"] = (f2 > 16.5).astype(int)
    out["c0__low_f3"] = (f3 < 37).astype(int)
    out["c0__f4_mid"] = ((f4 > -41) & (f4 < -39.8)).astype(int)
    out["c0__f6_high_f5_high"] = ((f6 > 25) & (f5 > 22)).astype(int)
    out["c0__f1_mid_f4_mid"] = ((f1 > 11) & (f1 < 15) & (f4 > -41) & (f4 < -38)).astype(int)
    return out
