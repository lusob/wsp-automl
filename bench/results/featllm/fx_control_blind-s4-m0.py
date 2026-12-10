import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"], df["f6"]

    # c1 evidence
    out["c1__f1_very_high"] = (f1 >= 15.0).astype(int)
    out["c1__f5_high"] = (f5 >= 19.7).astype(int)
    out["c1__f2_high"] = (f2 >= 16.4).astype(int)
    out["c1__f3_mid_f5_ok"] = ((f3 >= 44.5) & (f3 < 49.0) & (f5 >= 18.9)).astype(int)
    out["c1__f6_low_f5_high"] = ((f6 < 25) & (f5 >= 19.0)).astype(int)
    out["c1__f1_low_f5_high"] = ((f1 < 10.5) & (f5 >= 19.5)).astype(int)

    # c0 evidence
    out["c0__f3_very_high"] = (f3 >= 49.5).astype(int)
    out["c0__f2_low"] = (f2 < 15.4).astype(int)
    out["c0__f5_low"] = (f5 < 18.7).astype(int)
    out["c0__f1_mid_f6_high"] = ((f1 >= 11.0) & (f1 <= 13.0) & (f6 > 25)).astype(int)
    out["c0__f1_mid_f5_low"] = ((f1 >= 11.0) & (f1 <= 13.0) & (f5 < 19.5)).astype(int)
    out["c0__f3_low_f1_not_top"] = ((f3 < 41.0) & (f1 < 15.0)).astype(int)
    out["c0__f4_high"] = (f4 > -35.0).astype(int)

    return out
