import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"])

    # c0 evidence
    out["c0__f8_high"] = (f8 > -5.0).astype(int)
    out["c0__f8_high_f4_low"] = ((f8 > -5.0) & (f4 < -41.5)).astype(int)
    out["c0__f8_high_f5_high"] = ((f8 > -5.0) & (f5 > 18.0)).astype(int)
    out["c0__f1_very_high"] = (f1 > 15.5).astype(int)
    out["c0__f1_high_f5_high"] = ((f1 > 15.5) & (f5 > 18.0)).astype(int)
    out["c0__f8_f4_f5_combo"] = ((f8 > -5.0) & (f4 < -41.5) & (f5 > 18.0)).astype(int)

    # c1 evidence
    out["c1__f8_low"] = (f8 < -5.2).astype(int)
    out["c1__f8_very_low"] = (f8 < -6.5).astype(int)
    out["c1__f5_low"] = (f5 < 18.0).astype(int)
    out["c1__f4_high"] = (f4 > -41.0).astype(int)
    out["c1__f1_low_f8_low"] = ((f1 < 12.0) & (f8 < -5.2)).astype(int)
    out["c1__f6_high_f8_low"] = ((f6 > 24.5) & (f8 < -5.0)).astype(int)

    return out
