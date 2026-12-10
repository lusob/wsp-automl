import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4 = df["f1"], df["f2"], df["f3"], df["f4"]
    f5, f6, f7, f8 = df["f5"], df["f6"], df["f7"], df["f8"]

    # c0 rules: narrow band of f1 ~12-14, f2 ~18, low f6, f8 near -5
    out["c0__f1_mid"] = ((f1 >= 12.0) & (f1 <= 14.2)).astype(int)
    out["c0__f2_high_band"] = ((f2 >= 17.8) & (f2 <= 18.3)).astype(int)
    out["c0__f6_low"] = (f6 <= 23.8).astype(int)
    out["c0__f8_high"] = (f8 > -5.3).astype(int)
    out["c0__f5_high"] = ((f5 >= 19.3) & (f5 <= 19.65)).astype(int)
    out["c0__f4_mid"] = ((f4 >= -45.8) & (f4 <= -41.0)).astype(int)
    out["c0__combo"] = ((f1 >= 12.0) & (f1 <= 14.2) & (f2 >= 17.8) & (f6 <= 23.8)).astype(int)

    # c1 rules
    out["c1__f1_low"] = (f1 < 11.8).astype(int)
    out["c1__f1_high"] = (f1 > 15.0).astype(int)
    out["c1__f2_low"] = (f2 < 17.0).astype(int)
    out["c1__f6_high"] = (f6 > 24.0).astype(int)
    out["c1__f8_low"] = (f8 < -7.3).astype(int)
    out["c1__f5_low"] = (f5 < 19.0).astype(int)
    out["c1__f2_very_high"] = (f2 > 18.4).astype(int)
    out["c1__f4_extreme"] = ((f4 < -46.0) | (f4 > -40.0)).astype(int)

    return out
