import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__f1_mid_band"] = ((f1 >= 12.0) & (f1 <= 14.5)).astype(int)
    out["c0__f2_high"] = (f2 > 17.8).astype(int)
    out["c0__f6_low"] = (f6 < 23.8).astype(int)
    out["c0__f8_high"] = (f8 > -5.2).astype(int)
    out["c0__f5_high"] = (f5 > 19.3).astype(int)
    out["c0__combo_f1_f2_f6"] = ((f1 >= 12.0) & (f1 <= 14.5) & (f2 > 17.8) & (f6 < 23.8)).astype(int)

    # c1 evidence
    out["c1__f2_low"] = (f2 < 17.0).astype(int)
    out["c1__f1_outside_band"] = ((f1 < 11.8) | (f1 > 15.0)).astype(int)
    out["c1__f8_low"] = (f8 < -6.0).astype(int)
    out["c1__f6_high"] = (f6 > 24.0).astype(int)
    out["c1__f5_low"] = (f5 < 19.0).astype(int)
    out["c1__f3_high_f2_low"] = ((f3 > 66.0) & (f2 < 17.0)).astype(int)
    out["c1__f4_very_low"] = (f4 < -46.0).astype(int)

    return out
