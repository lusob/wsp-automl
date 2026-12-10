import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f5_high"] = (f5 >= 20.3).astype(int)
    out["c1__f1_14_25"] = ((f1 > 13.5) & (f1 < 15.0)).astype(int)
    out["c1__f4_less_negative"] = (f4 > -39.5).astype(int)
    out["c1__f3_very_high"] = (f3 >= 47.5).astype(int)
    out["c1__f6_low_f5_mid"] = ((f6 < 25) & (f5 >= 19.0)).astype(int)
    out["c1__f1_mid_f2_high"] = ((f1 > 12) & (f1 < 15) & (f2 >= 15.6)).astype(int)
    out["c1__f5_high_f4_mid"] = ((f5 >= 19.5) & (f4 > -42.5)).astype(int)

    # c0 evidence
    out["c0__f5_low"] = (f5 < 19.0).astype(int)
    out["c0__f4_very_negative"] = (f4 < -42.5).astype(int)
    out["c0__f1_15_72"] = (f1 > 15.0).astype(int)
    out["c0__f1_low"] = (f1 < 12.0).astype(int)
    out["c0__f2_extreme"] = ((f2 < 14.5) | (f2 > 16.3)).astype(int)
    out["c0__f6_high_f1_high"] = ((f6 > 25) & (f1 > 15.0)).astype(int)
    out["c0__f5_low_f4_neg"] = ((f5 < 19.7) & (f4 < -40.0)).astype(int)

    return out
