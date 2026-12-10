import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f1_high"] = (f1 >= 15.0).astype(int)
    out["c1__f4_very_low"] = (f4 < -43.0).astype(int)
    out["c1__f1_high_f4_low"] = ((f1 >= 14.0) & (f4 < -42.0)).astype(int)
    out["c1__f2_lowish_f3_low"] = ((f2 < 15.8) & (f3 < 45.0)).astype(int)
    out["c1__f1_high_f3_mid"] = ((f1 >= 14.0) & (f3 < 46.0) & (f3 > 42.0)).astype(int)
    out["c1__f5_very_low"] = (f5 < 17.0).astype(int)

    # c0 evidence
    out["c0__f1_low_mid"] = ((f1 > 10.5) & (f1 < 13.5)).astype(int)
    out["c0__f1_11"] = ((f1 > 10.5) & (f1 < 12.0)).astype(int)
    out["c0__f2_high_f1_mid"] = ((f2 > 16.5) & (f1 < 15.0) & (f1 > 10.5)).astype(int)
    out["c0__f3_high_f4_mid"] = ((f3 > 47.0) & (f4 > -43.0) & (f1 < 15.0)).astype(int)
    out["c0__f1_mid_f4_mid"] = ((f1 < 13.5) & (f1 > 10.5) & (f4 > -42.6)).astype(int)
    out["c0__f5_high_f3_low"] = ((f5 > 21.5) & (f3 < 42.0)).astype(int)

    return out
