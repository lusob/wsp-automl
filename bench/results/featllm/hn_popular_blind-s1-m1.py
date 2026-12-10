import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8, f9 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8","f9"])

    # c1 evidence
    out["c1__f6_high"] = (f6 > -33).astype(int)
    out["c1__f7_rare_level"] = (f7.isin(["L0", "L5", "L4"])).astype(int)
    out["c1__f1_low_f3_high"] = ((f1 < 43) & (f3 > -8)).astype(int)
    out["c1__f3_mid_band"] = ((f3 > -10.5) & (f3 < -7)).astype(int)
    out["c1__f5_mid"] = ((f5 > -31) & (f5 < -29.5)).astype(int)
    out["c1__f9_high_f5_mid"] = ((f9 > 15) & (f5 > -31)).astype(int)
    out["c1__f7_L0"] = (f7 == "L0").astype(int)

    # c0 evidence
    out["c0__f3_very_low"] = (f3 < -11).astype(int)
    out["c0__f7_L3"] = (f7 == "L3").astype(int)
    out["c0__f6_low"] = (f6 < -33).astype(int)
    out["c0__f5_extreme"] = ((f5 < -31.5) | (f5 > -29)).astype(int)
    out["c0__f2_high"] = (f2 > 48).astype(int)
    out["c0__f7_L6"] = (f7 == "L6").astype(int)
    out["c0__f3_low_f6_low"] = ((f3 < -12) & (f6 < -33)).astype(int)

    return out
