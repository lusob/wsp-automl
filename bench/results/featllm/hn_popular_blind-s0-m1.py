import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f3, f4, f5, f6, f7, f9 = (df[c] for c in ["f1", "f3", "f4", "f5", "f6", "f7", "f9"])

    # c1 evidence
    out["c1__f5_very_low"] = (f5 <= -33.5).astype(int)
    out["c1__f7_is_L3"] = (f7 == "L3").astype(int)
    out["c1__f6_base"] = (f6 <= -33.5).astype(int)
    out["c1__f9_base"] = (f9 <= 11).astype(int)
    out["c1__L3_and_f5_low"] = ((f7 == "L3") & (f5 <= -33.5)).astype(int)
    out["c1__f3_high_f5_low"] = ((f3 >= -7.5) & (f5 <= -31.5) & (f7 == "L3")).astype(int)
    out["c1__f3_very_low_f4_low"] = ((f3 <= -15.5) & (f4 <= 7)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = (f7.notna() & (f7 != "L3")).astype(int)
    out["c0__f5_high"] = (f5 >= -29.5).astype(int)
    out["c0__f6_high"] = (f6 >= -33).astype(int)
    out["c0__f9_high"] = (f9 >= 15).astype(int)
    out["c0__f3_mid"] = ((f3 > -15) & (f3 < -10.8)).astype(int)
    out["c0__f5_mid_f3_high"] = ((f5 > -31.5) & (f3 > -8)).astype(int)
    out["c0__f1_low_f5_mid"] = ((f1 < 43) & (f5 > -33.5)).astype(int)

    return out
