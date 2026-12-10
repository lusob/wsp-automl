import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__f8_high"] = (f8 > -4.95).astype(int)
    out["c0__f8_high_f5_high"] = ((f8 > -4.95) & (f5 > 15)).astype(int)
    out["c0__f1_very_high"] = (f1 > 16).astype(int)
    out["c0__f8_very_high"] = (f8 > -4.45).astype(int)
    out["c0__f8_high_f4_low"] = ((f8 > -5) & (f4 < -41)).astype(int)
    out["c0__f1_high_f5_high"] = ((f1 > 15) & (f5 > 18)).astype(int)

    # c1 evidence
    out["c1__f8_low"] = (f8 < -5.05).astype(int)
    out["c1__f8_very_low"] = (f8 < -6).astype(int)
    out["c1__f5_low"] = (f5 < 15).astype(int)
    out["c1__f1_moderate"] = ((f1 < 15) & (f8 < -5)).astype(int)
    out["c1__f6_high"] = (f6 > 24.5).astype(int) & (f8 < -4.55).astype(int)
    out["c1__f7_low"] = (f7 < -32.5).astype(int)
    return out
