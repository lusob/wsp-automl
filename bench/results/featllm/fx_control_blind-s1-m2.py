import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"], df["f6"]

    # c1 evidence
    out["c1__f1_lowest"] = (f1 < 10.5).astype(int)
    out["c1__f2_mid_band"] = ((f2 >= 15.3) & (f2 <= 16.3)).astype(int)
    out["c1__f3_high_f6_low"] = ((f3 > 47) & (f6 < 25)).astype(int)
    out["c1__f1_max_f6_low"] = ((f1 > 15) & (f6 < 25)).astype(int)
    out["c1__f4_very_neg"] = (f4 < -41.5).astype(int)
    out["c1__lowf1_midf2"] = ((f1 < 10.5) & (f2 >= 15.5) & (f2 <= 16.3)).astype(int)

    # c0 evidence
    out["c0__f2_high"] = (f2 > 16.5).astype(int)
    out["c0__f2_low"] = (f2 < 15.3).astype(int)
    out["c0__f1_14"] = ((f1 > 13.5) & (f1 < 15)).astype(int)
    out["c0__f4_less_neg"] = (f4 > -35).astype(int)
    out["c0__f1_11_f3_mid"] = ((f1 > 11) & (f1 < 12) & (f3 < 45)).astype(int)
    out["c0__f1_max_f6_high"] = ((f1 > 15) & (f6 > 25)).astype(int)
    out["c0__f5_mid_low"] = ((f5 > 17.5) & (f5 < 19.5) & (f2 > 15.2) & (f3 < 47)).astype(int)

    return out
