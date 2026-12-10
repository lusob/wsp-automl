import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__f5_high"] = (f5 >= 20.6).astype(int)
    out["c1__f5_mid_high"] = (f5 >= 19.8).astype(int) & (f1 < 15).astype(int)
    out["c1__f3_very_high"] = (f3 >= 47.5).astype(int) & (f5 >= 19).astype(int)
    out["c1__f6_low_f5_ok"] = ((f6 < 25) & (f5 >= 19.0) & (f1 >= 12)).astype(int)
    out["c1__f1_1425_f3_high"] = ((f1.round(2) == 14.25) & (f3 >= 45)).astype(int)
    out["c1__f2_high"] = (f2 >= 16.5).astype(int) & (f1 < 15).astype(int)
    out["c1__f4_mid_f5_ok"] = ((f4 > -41.6) & (f4 < -37.9) & (f5 >= 19.0)).astype(int)

    # c0 evidence
    out["c0__f5_low"] = (f5 < 19.0).astype(int)
    out["c0__f1_max"] = (f1 >= 15.5).astype(int)
    out["c0__f6_high_f5_lowish"] = ((f6 > 25) & (f5 < 20.0)).astype(int)
    out["c0__f2_low"] = (f2 < 14.5).astype(int)
    out["c0__f4_very_low"] = (f4 < -44.5).astype(int) | ((f4 < -42.5) & (f5 < 20)).astype(int)
    out["c0__f3_low_f6_high"] = ((f3 < 42) & (f6 > 25) & (f5 < 21)).astype(int)
    out["c0__f1_min_f6_high"] = ((f1 < 10) & (f6 > 25) & (f5 < 21)).astype(int)

    return out.fillna(0).astype(int)
