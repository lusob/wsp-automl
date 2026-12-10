import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__high_f1_high_f3"] = ((f1 > 15) & (f3 > 69)).astype(int)
    out["c0__high_f3_high_f8"] = ((f3 >= 69) & (f8 > -6.8)).astype(int)
    out["c0__very_high_f8"] = ((f8 > -4.5) & (f3 > 65)).astype(int)
    out["c0__f1_mid_high_f3"] = ((f1 > 12) & (f3 > 69) & (f6 < 26)).astype(int)
    out["c0__high_f1_normal_f6"] = ((f1 > 15) & (f6 < 25.5) & (f8 > -7)).astype(int)
    out["c0__f3_very_high"] = (f3 > 72).astype(int)

    # c1 evidence
    out["c1__low_f1"] = (f1 < 11.5).astype(int)
    out["c1__low_f3"] = (f3 < 62).astype(int)
    out["c1__low_f8"] = (f8 < -7).astype(int)
    out["c1__high_f2_low_f3"] = ((f2 > 18.3) & (f3 < 65)).astype(int)
    out["c1__low_f1_mod_f3"] = ((f1 < 12) & (f3 < 70)).astype(int)
    out["c1__high_f6"] = (f6 > 25.5).astype(int)
    out["c1__low_f4"] = (f4 < -45.5).astype(int)
    return out
