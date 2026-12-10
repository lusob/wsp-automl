import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5, f6, f7 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"], df["f6"], df["f7"]

    # c1 evidence
    out["c1__f7_L3_f1_high"] = ((f7 == "L3") & (f1 > 43)).astype(int)
    out["c1__low_f4_midf3"] = ((f4 < 4.5) & (f3 < -12.5) & (f3 > -17)).astype(int)
    out["c1__f5_mid"] = ((f5 > -31.5) & (f5 < -30.5) & (f7 == "L3")).astype(int)
    out["c1__f6_high"] = ((f6 > -33) & (f7 == "L3")).astype(int)
    out["c1__f3_band"] = ((f3 > -16.0) & (f3 < -13.6) & (f7 == "L3")).astype(int)
    out["c1__f4_very_low"] = ((f4 > 0) & (f4 < 3.0) & (f3 < -12.5)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = (f7.notna() & (f7 != "L3")).astype(int)
    out["c0__f3_high"] = ((f3 > -10.0) & (f4 < 12)).astype(int)
    out["c0__f2_high"] = (f2 > 48).astype(int)
    out["c0__f5_high"] = (f5 > -29.5).astype(int)
    out["c0__f1_low"] = (f1 < 43).astype(int)
    out["c0__f4_mid_high"] = ((f4 > 8.5) & (f4 < 15)).astype(int)
    out["c0__f3_m13_43"] = ((f3 > -13.6) & (f3 < -13.2)).astype(int)
    return out
