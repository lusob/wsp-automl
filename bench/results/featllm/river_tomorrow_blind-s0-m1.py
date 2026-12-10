import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"]
    f6, f7, f8, f9, f10 = df["f6"], df["f7"], df["f8"], df["f9"], df["f10"]

    # Evidence for c0
    out["c0__f8_near_41_7"] = ((f8 > -42.5) & (f8 < -41.0)).astype(int)
    out["c0__f9_mid_band"] = ((f9 > 9.6) & (f9 < 9.81)).astype(int)
    out["c0__f6_high"] = (f6 > -31.75).astype(int)
    out["c0__f4_lowish"] = ((f4 < 19.7) & (f4 > 18.0)).astype(int)
    out["c0__baseline_f2_f10"] = ((f2 < 44.9) & (f10 >= 10.16)).astype(int)
    out["c0__f1_low_f2_base"] = ((f1 < 44.17) & (f2 < 45.0) & (f10 >= 10.1)).astype(int)
    out["c0__f8_mid_f9_mid"] = ((f8 > -46.0) & (f8 < -45.0) & (f9 < 9.7)).astype(int)

    # Evidence for c1
    out["c1__f10_reduced"] = (f10 < 10.0).astype(int)
    out["c1__f9_low"] = (f9 < 9.3).astype(int)
    out["c1__f9_top"] = (f9 >= 9.852).astype(int)
    out["c1__f4_high"] = (f4 > 20.08).astype(int)
    out["c1__f8_very_low"] = (f8 < -48.0).astype(int)
    out["c1__f3_extreme"] = ((f3 <= -32.0) & (f2 < 48.0)).astype(int)
    out["c1__f8_low_f6_low"] = ((f8 < -46.5) & (f6 < -31.8) & (f4 > 19.7)).astype(int)
    out["c1__f3_high"] = (f3 >= -24.0).astype(int)

    return out
