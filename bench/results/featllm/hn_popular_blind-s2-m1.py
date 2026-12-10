import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1 = pd.to_numeric(df["f1"], errors="coerce")
    f3 = pd.to_numeric(df["f3"], errors="coerce")
    f4 = pd.to_numeric(df["f4"], errors="coerce")
    f5 = pd.to_numeric(df["f5"], errors="coerce")
    f6 = pd.to_numeric(df["f6"], errors="coerce")
    f9 = pd.to_numeric(df["f9"], errors="coerce")
    f7 = df["f7"].astype(str)

    # c1 evidence
    out["c1__f3_mid_low"] = ((f3 <= -9.0) & (f3 >= -16.0)).astype(int)
    out["c1__f6_low"] = (f6 < -33.0).astype(int)
    out["c1__f3_mid_and_f6_low"] = ((f3 <= -9.0) & (f3 >= -16.0) & (f6 < -33.0)).astype(int)
    out["c1__f1_low"] = (f1 < 43.0).astype(int)
    out["c1__f9_base"] = (f9 < 15.0).astype(int)
    out["c1__f3_around_11"] = ((f3 <= -10.8) & (f3 >= -11.3)).astype(int)
    out["c1__f1_low_f6_low"] = ((f1 < 43.0) & (f6 < -33.0) & (f4 > 4.5)).astype(int)

    # c0 evidence
    out["c0__f3_high"] = (f3 > -9.0).astype(int)
    out["c0__f6_high"] = (f6 > -33.0).astype(int)
    out["c0__f9_high"] = (f9 > 15.0).astype(int)
    out["c0__f7_L5_L6"] = f7.isin(["L5", "L6"]).astype(int)
    out["c0__f3_very_high"] = (f3 > -8.0).astype(int)
    out["c0__f3_high_or_f6_high"] = ((f3 > -9.0) | (f6 > -33.0)).astype(int)
    out["c0__f5_high_f4_mid"] = ((f5 > -30.5) & (f4 > 5.5) & (f4 < 8.0)).astype(int)
    return out
