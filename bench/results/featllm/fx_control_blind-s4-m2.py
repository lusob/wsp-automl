import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # Evidence for c1
    out["c1__f5_high"] = (f5 > 20.0).astype(int)
    out["c1__f2_high"] = (f2 >= 16.4).astype(int)
    out["c1__f1_max"] = (f1 >= 15.0).astype(int)
    out["c1__f5_mid_high_f2_ok"] = ((f5 > 19.0) & (f2 > 15.9)).astype(int)
    out["c1__f3_mid_f2_high"] = ((f3 > 43.5) & (f3 < 48.0) & (f2 > 16.2)).astype(int)
    out["c1__f4_very_low_f5_ok"] = ((f4 < -44.5) & (f5 > 19.0)).astype(int)

    # Evidence for c0
    out["c0__f5_low"] = (f5 < 18.5).astype(int)
    out["c0__f3_very_high"] = (f3 >= 49.5).astype(int)
    out["c0__f2_low"] = (f2 < 15.1).astype(int)
    out["c0__f4_high"] = (f4 > -39.2).astype(int)
    out["c0__f5_lowish_f6_high"] = ((f5 < 19.9) & (f6 > 25.0)).astype(int)
    out["c0__f1_mid_f5_lowish"] = ((f1 > 12.0) & (f1 < 13.5) & (f5 < 19.9)).astype(int)

    return out
