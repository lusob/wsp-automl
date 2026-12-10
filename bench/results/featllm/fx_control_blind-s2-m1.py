import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f1_max"] = (f1 >= 15.0).astype(int)
    out["c1__f1_high"] = (f1 >= 13.5).astype(int)
    out["c1__f4_very_neg"] = (f4 < -43.0).astype(int)
    out["c1__f3_lowmid"] = ((f3 < 46.5) & (f1 >= 13.5)).astype(int)
    out["c1__f5_low"] = (f5 < 18.7).astype(int)
    out["c1__f4_neg_f1_high"] = ((f4 < -42.0) & (f1 >= 12.0)).astype(int)

    # c0 evidence
    out["c0__f1_low"] = (f1 <= 11.5).astype(int)
    out["c0__f3_high"] = (f3 > 47.5).astype(int)
    out["c0__f1_mid_f3_high"] = ((f1 <= 13.0) & (f3 > 46.0)).astype(int)
    out["c0__f4_mild_f1_low"] = ((f4 > -42.0) & (f1 <= 13.0)).astype(int)
    out["c0__f3_high_f2_low"] = ((f3 > 47.0) & (f2 < 15.5)).astype(int)
    out["c0__f5_high_f1_low"] = ((f5 > 19.3) & (f1 <= 12.0)).astype(int)

    return out
