import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4 = df["f1"], df["f2"], df["f3"], df["f4"]
    f5, f6, f7, f8 = df["f5"], df["f6"], df["f7"], df["f8"]

    # c0 evidence
    out["c0__high_f8_high_f1"] = ((f8 > -5.5) & (f1 > 13.0)).fillna(False).astype(int)
    out["c0__very_high_f6"] = (f6 > 26.5).fillna(False).astype(int)
    out["c0__high_f3_low_f2"] = ((f3 > 71.0) & (f2 < 16.5)).fillna(False).astype(int)
    out["c0__f8_above_-4.6"] = ((f8 > -4.6) & (f1 < 20.0)).fillna(False).astype(int)
    out["c0__low_f4_high_f8"] = ((f4 < -47.0) & (f8 > -6.0)).fillna(False).astype(int)
    out["c0__f5_max_f6_high"] = ((f5 > 19.5) & (f6 > 25.8) & (f8 > -9.0) & (f8 < -4.0)).fillna(False).astype(int)

    # c1 evidence
    out["c1__low_f8"] = (f8 < -7.5).fillna(False).astype(int)
    out["c1__low_f3"] = (f3 < 62.0).fillna(False).astype(int)
    out["c1__low_f1"] = (f1 < 11.3).fillna(False).astype(int)
    out["c1__low_f5"] = (f5 < 17.5).fillna(False).astype(int)
    out["c1__mid_f6_mid_f8"] = ((f6 < 25.5) & (f8 < -5.6)).fillna(False).astype(int)
    out["c1__high_f4"] = (f4 > -40.0).fillna(False).astype(int)
    out["c1__high_f2_low_f1"] = ((f2 > 18.0) & (f1 < 13.0)).fillna(False).astype(int)
    return out
