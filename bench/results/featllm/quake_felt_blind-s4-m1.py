import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4 = df["f1"], df["f2"], df["f3"], df["f4"]
    f5, f6, f7, f8 = df["f5"], df["f6"], df["f7"], df["f8"]

    # Evidence for c0
    out["c0__high_f1_high_f3"] = ((f1 >= 15) & (f3 >= 69)).astype(int)
    out["c0__high_f8_high_f3"] = ((f8 > -6.8) & (f3 >= 69)).astype(int)
    out["c0__very_high_f8_f3_mid"] = ((f8 > -4.8) & (f3 > 65)).astype(int)
    out["c0__f1_f3_f8_combo"] = ((f1 > 12) & (f3 > 69) & (f8 > -6.8)).astype(int)
    out["c0__f4_mid_f3_high"] = ((f4 > -45) & (f3 > 69) & (f8 > -7)).astype(int)
    out["c0__f6_normal_f1_high"] = ((f6 < 26) & (f1 > 15) & (f3 > 65)).astype(int)

    # Evidence for c1
    out["c1__low_f3"] = (f3 < 65).astype(int)
    out["c1__low_f8"] = (f8 < -7).astype(int)
    out["c1__low_f1"] = (f1 < 11.5).astype(int)
    out["c1__low_f4"] = (f4 < -45).astype(int)
    out["c1__high_f6"] = (f6 > 26).astype(int)
    out["c1__high_f2_low_f3"] = ((f2 > 18.3) & (f3 < 66)).astype(int)
    out["c1__f3_band_low_f1"] = ((f3 >= 66) & (f3 <= 69.1) & (f1 < 11.5)).astype(int)

    return out
