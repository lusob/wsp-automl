import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__f1_very_high"] = (f1 >= 17.0).astype(int)
    out["c0__f8_high"] = (f8 > -6.2).astype(int)
    out["c0__f3_high_f2_low"] = ((f3 > 69.0) & (f2 < 16.5)).astype(int)
    out["c0__f1_high_f8_high"] = ((f1 > 14.5) & (f8 > -6.0)).astype(int)
    out["c0__f1_high_f2_low"] = ((f1 > 12.9) & (f2 < 16.5)).astype(int)
    out["c0__f5_normal_f8_high"] = ((f5 > 18.0) & (f8 > -6.2) & (f1 > 12.5)).astype(int)

    # c1 evidence
    out["c1__f8_very_low"] = (f8 < -7.0).astype(int)
    out["c1__f1_low"] = (f1 < 11.5).astype(int)
    out["c1__f2_high_f1_low"] = ((f2 > 18.4) & (f1 < 12.0)).astype(int)
    out["c1__f4_very_low"] = (f4 < -45.5).astype(int)
    out["c1__f3_low"] = (f3 < 62.5).astype(int)
    out["c1__f5_low"] = (f5 < 15.0).astype(int)
    out["c1__f6_high"] = (f6 > 25.0).astype(int)
    return out
