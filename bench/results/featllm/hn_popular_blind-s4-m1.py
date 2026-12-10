import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"]
    f6, f7, f8, f9 = df["f6"], df["f7"].astype(str), df["f8"], df["f9"]

    base = (f7 == "L3") & (f6 < -33) & (f9 < 15)

    # c1 rules
    out["c1__L3_base"] = base.astype(int)
    out["c1__f4_mid_high"] = ((f4 >= 5) & (f4 <= 12)).astype(int)
    out["c1__f5_mid"] = ((f5 >= -32) & (f5 <= -29.5)).astype(int)
    out["c1__f3_mid"] = ((f3 >= -14) & (f3 <= -5.5)).astype(int)
    out["c1__base_f4_f5"] = (base & (f4 >= 5) & (f4 <= 12) & (f5 >= -32) & (f5 <= -29.5)).astype(int)
    out["c1__f6_low"] = (f6 < -33).astype(int)

    # c0 rules
    out["c0__not_L3"] = (f7 != "L3").astype(int)
    out["c0__f6_high"] = (f6 > -33).astype(int)
    out["c0__f9_high"] = (f9 > 15).astype(int)
    out["c0__f4_low"] = (f4 < 5).astype(int)
    out["c0__f4_very_high"] = (f4 > 12.5).astype(int)
    out["c0__f5_high"] = (f5 > -29.5).astype(int)
    out["c0__f5_very_low"] = (f5 < -32.5).astype(int)
    out["c0__f3_very_low"] = (f3 < -14.5).astype(int)

    return out
