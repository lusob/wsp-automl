import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f2, f4, f5, f9, f10, f11 = df["f2"], df["f4"], df["f5"], df["f9"], df["f10"], df["f11"]

    # c0 evidence
    out["c0__f10_very_neg"] = (f10 < -4.9).astype(int)
    out["c0__f2_high"] = (f2 > 50.0).astype(int)
    out["c0__f9_low"] = (f9 < 8.0).astype(int)
    out["c0__f4_low"] = (f4 < 10.0).astype(int)
    out["c0__f5_low"] = (f5 < -33.0).astype(int)
    out["c0__f11_high_f10_neg"] = ((f11 > 60.0) & (f10 < 0)).astype(int)
    out["c0__f2_mid_f10_neg"] = ((f2 > 49.3) & (f10 < -3.0)).astype(int)

    # c1 evidence
    out["c1__f10_pos"] = (f10 > 0).astype(int)
    out["c1__f2_low"] = (f2 < 48.5).astype(int)
    out["c1__f9_high"] = (f9 > 8.6).astype(int)
    out["c1__f4_high"] = (f4 > 14.0).astype(int)
    out["c1__f5_high"] = (f5 > -31.5).astype(int)
    out["c1__f11_low_f10_mild"] = ((f11 < 55.0) & (f10 > -5.0)).astype(int)

    return out
