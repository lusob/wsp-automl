import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"]
    f6, f7, f8, f9, f10 = df["f6"], df["f7"], df["f8"], df["f9"], df["f10"]

    # c0 rules
    out["c0__f10_low"] = (f10 < 5).astype(int)
    out["c0__f7_very_low"] = (f7 < -25).astype(int)
    out["c0__f5_very_low"] = (f5 < -29.7).astype(int)
    out["c0__f1_low"] = (f1 < 44.05).astype(int)
    out["c0__f6_low_f10_low"] = ((f6 < -33.2) & (f10 < 9)).astype(int)
    out["c0__f9_mid_low"] = ((f9 < 8.5) & (f9 > 7.5)).astype(int)
    out["c0__f7_low_f10_mid"] = ((f7 < -24.4) & (f10 < 8.0)).astype(int)

    # c1 rules
    out["c1__f10_high"] = (f10 >= 9.5).astype(int)
    out["c1__f7_high"] = (f7 > -24.0).astype(int)
    out["c1__f5_high"] = (f5 > -29.5).astype(int)
    out["c1__f1_normal"] = (f1 >= 44.1).astype(int)
    out["c1__f6_not_low"] = (f6 > -33.0).astype(int)
    out["c1__f10_pos_f7_mid"] = ((f10 > 6) & (f7 > -27.5)).astype(int)
    out["c1__f3_mid"] = ((f3 <= -25) & (f3 >= -31)).astype(int)

    return out
