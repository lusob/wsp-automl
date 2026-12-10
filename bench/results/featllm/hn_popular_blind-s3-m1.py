import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"], df["f6"]
    f7 = df["f7"].astype(str)

    # c1 evidence
    out["c1__f7_is_L3"] = (f7 == "L3").astype(int)
    out["c1__f4_low"] = (f4 < 4.5).astype(int)
    out["c1__f5_mid_band"] = ((f5 > -32.4) & (f5 < -29.5)).astype(int)
    out["c1__f3_very_neg"] = ((f3 <= -12.9) & (f3 >= -16.5)).astype(int)
    out["c1__L3_and_f4_low"] = ((f7 == "L3") & (f4 < 4.5) & (f4 > 0)).astype(int)
    out["c1__f5_eq_3091_L3"] = ((f5.round(2) == -30.91) & (f7 == "L3") & (f2 < 45)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = (f7.isin(["L0", "L2", "L5"])).astype(int)
    out["c0__f3_less_neg"] = (f3 > -12.0).astype(int)
    out["c0__f5_extreme"] = ((f5 <= -32.5) | (f5 >= -29.5)).astype(int)
    out["c0__f2_high"] = (f2 > 45).astype(int)
    out["c0__f4_mid_high"] = ((f4 > 8.5) & (f4 < 15) ).astype(int)
    out["c0__f1_low_f4_mod"] = ((f1 < 43) & (f4 > 2) ).astype(int)
    out["c0__f4_negative"] = (f4 < 0).astype(int)
    return out
