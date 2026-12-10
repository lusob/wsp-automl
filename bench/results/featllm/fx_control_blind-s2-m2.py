import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6 = (df[c] for c in ["f1", "f2", "f3", "f4", "f5", "f6"])

    # c1 evidence
    out["c1__high_f1"] = (f1 >= 15.0).astype(int)
    out["c1__very_negative_f4"] = (f4 < -43.0).astype(int)
    out["c1__f4_mild"] = (f4 > -39.5).astype(int)
    out["c1__low_f3"] = (f3 < 43.5).astype(int)
    out["c1__high_f1_and_not_high_f3"] = ((f1 >= 14.0) & (f3 < 47.0)).astype(int)
    out["c1__lowest_f1"] = (f1 < 10.5).astype(int)

    # c0 evidence
    out["c0__f4_mid_band"] = ((f4 >= -43.0) & (f4 <= -39.5)).astype(int)
    out["c0__high_f3"] = (f3 > 47.0).astype(int)
    out["c0__f1_around_11"] = ((f1 > 10.5) & (f1 < 12.0)).astype(int)
    out["c0__midlow_f1_mid_f4"] = ((f1 < 13.5) & (f4 >= -43.0) & (f4 <= -39.5)).astype(int)
    out["c0__high_f3_not_top_f1"] = ((f3 > 46.5) & (f1 < 15.0)).astype(int)

    return out
