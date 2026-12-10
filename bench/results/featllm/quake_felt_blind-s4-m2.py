import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__high_f1_high_f3"] = ((f1 >= 15) & (f3 >= 69)).astype(int)
    out["c0__high_f8_high_f3"] = ((f8 > -4.6) & (f3 > 65)).astype(int)
    out["c0__low_f6_high_f3"] = ((f6 < 23.6) & (f3 > 65)).astype(int)
    out["c0__f3_ge69_f8_gt_neg6_8"] = ((f3 >= 69) & (f8 > -6.8) & (f6 < 26)).astype(int)
    out["c0__f1_gt13_f8_gt_neg6_5_f3"] = ((f1 > 13) & (f8 > -6.5) & (f3 > 65) & (f6 < 26)).astype(int)
    out["c0__very_high_f3"] = (f3 > 71).astype(int)

    # c1 evidence
    out["c1__low_f3"] = (f3 < 63).astype(int)
    out["c1__low_f8"] = (f8 < -7.0).astype(int)
    out["c1__low_f1"] = (f1 < 11.5).astype(int)
    out["c1__f6_mid_high"] = ((f6 >= 23.65) & (f6 < 30)).astype(int)
    out["c1__very_high_f6"] = (f6 > 28).astype(int)
    out["c1__low_f2_low_f1"] = ((f2 < 16.6) & (f1 < 14)).astype(int)
    out["c1__low_f4_low_f3"] = ((f4 < -45) & (f3 < 66)).astype(int)

    return out
