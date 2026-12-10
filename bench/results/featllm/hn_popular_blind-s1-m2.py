import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"], df["f6"]
    f7 = df["f7"].astype(str)

    # c1 evidence
    out["c1__f6_high"] = (f6 > -33).astype(int)
    out["c1__f7_not_L3"] = (f7.isin(["L0", "L4", "L5"])).astype(int)
    out["c1__f5_mid"] = ((f5 <= -29.5) & (f5 >= -31.2)).astype(int)
    out["c1__f3_moderate"] = ((f3 > -11) & (f3 < -7)).astype(int)
    out["c1__f1_low"] = (f1 < 43).astype(int)
    out["c1__f5_mid_f3_high"] = ((f5 <= -29.5) & (f5 >= -31.2) & (f3 > -11)).astype(int)

    # c0 evidence
    out["c0__f3_very_low"] = (f3 < -12).astype(int)
    out["c0__f5_extreme"] = ((f5 <= -31.5) | (f5 >= -29.2)).astype(int)
    out["c0__f6_low"] = (f6 < -33).astype(int)
    out["c0__f7_L3"] = (f7 == "L3").astype(int)
    out["c0__f1_high"] = (f1 > 43).astype(int)
    out["c0__f2_high"] = (f2 > 48).astype(int)
    out["c0__L3_f6low_f3low"] = ((f7 == "L3") & (f6 < -33) & (f3 < -12)).astype(int)
    return out
