import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"]
    f6, f7, f8, f9, f10 = df["f6"], df["f7"], df["f8"], df["f9"], df["f10"]

    # c0 evidence
    out["c0__f3_high"] = (f3 > -27).astype(int)
    out["c0__f5_low"] = (f5 < -29.9).astype(int)
    out["c0__f9_high"] = (f9 > 9.77).astype(int)
    out["c0__f3_high_f9_high"] = ((f3 > -27) & (f9 > 9.7)).astype(int)
    out["c0__f5_low_f7_low"] = ((f5 < -29.9) & (f7 < -24.9)).astype(int)
    out["c0__f10_negative"] = (f10 < 0).astype(int)
    out["c0__f3_high_f5_low"] = ((f3 > -27) & (f5 < -29.5)).astype(int)

    # c1 evidence
    out["c1__f3_low"] = (f3 < -29).astype(int)
    out["c1__f9_low"] = (f9 < 9.3).astype(int)
    out["c1__f5_high"] = (f5 > -29.0).astype(int)
    out["c1__f7_high"] = (f7 > -23.6).astype(int)
    out["c1__f3_low_f5_high"] = ((f3 < -29) & (f5 > -29.5)).astype(int)
    out["c1__f4_high"] = (f4 > 20.0).astype(int)
    out["c1__f9_low_f10_high"] = ((f9 < 9.3) & (f10 > 9.5)).astype(int)
    return out
