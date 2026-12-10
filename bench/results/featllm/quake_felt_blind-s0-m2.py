import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7, f8 = (df[c] for c in ["f1","f2","f3","f4","f5","f6","f7","f8"])

    # c0 evidence
    out["c0__f3_very_high"] = (f3 > 71.0).astype(int)
    out["c0__f6_very_high"] = (f6 > 27.0).astype(int)
    out["c0__f1_high_f8_high"] = ((f1 > 13.0) & (f8 > -5.5)).astype(int)
    out["c0__f4_low_f8_high"] = ((f4 < -46.5) & (f8 > -6.0)).astype(int)
    out["c0__f7_low_f6_high"] = ((f7 < -33.0) & (f6 > 26.0)).astype(int)
    out["c0__f1_mid_high_f3_high"] = ((f1 > 13.1) & (f1 < 19.0) & (f3 > 70.0)).astype(int)

    # c1 evidence
    out["c1__f3_low"] = (f3 < 62.0).astype(int)
    out["c1__f8_very_low"] = (f8 < -8.5).astype(int)
    out["c1__f2_high_f8_low"] = ((f2 > 18.5) & (f8 < -6.0)).astype(int)
    out["c1__f6_typical"] = ((f6 > 23.5) & (f6 < 26.0)).astype(int)
    out["c1__f1_low"] = (f1 < 12.5).astype(int)
    out["c1__f3_mid_f8_mid"] = ((f3 >= 62.0) & (f3 <= 70.0) & (f8 < -5.5)).astype(int)
    out["c1__f5_low"] = (f5 < 18.0).astype(int)

    return out
