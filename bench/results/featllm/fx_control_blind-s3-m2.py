import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f5_high"] = (f5 > 20.6).astype(int)
    out["c1__f1_mid_high"] = ((f1 > 13.5) & (f1 < 15.0)).astype(int)
    out["c1__f4_less_negative"] = (f4 > -39.0).astype(int)
    out["c1__f1_14_f5_ge19"] = ((f1 > 13.5) & (f1 < 15.0) & (f5 >= 19.0)).astype(int)
    out["c1__f3_high_f5_ok"] = ((f3 > 45.0) & (f5 > 19.0) & (f4 > -42.0)).astype(int)
    out["c1__f5_mid_f4_mid"] = ((f5 > 19.0) & (f4 > -41.6) & (f4 < -38.0) & (f1 < 15.0)).astype(int)

    # c0 evidence
    out["c0__f5_low"] = (f5 < 18.9).astype(int)
    out["c0__f4_very_negative"] = (f4 < -43.0).astype(int)
    out["c0__f1_max"] = (f1 > 15.0).astype(int)
    out["c0__f1_max_f5_not_extreme"] = ((f1 > 15.0) & (f5 < 21.2)).astype(int)
    out["c0__f3_low"] = (f3 < 40.0).astype(int) & (f5 < 20.0).astype(int)
    out["c0__f2_low_f4_low"] = ((f2 < 15.0) & (f4 < -42.0)).astype(int)

    return out.fillna(0).astype(int)
