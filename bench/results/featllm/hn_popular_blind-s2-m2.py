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
    out["c1__f5_m3188"] = ((f5 - (-31.88)).abs() < 0.05).astype(int)
    out["c1__f6_low"] = (f6 <= -33.0).astype(int)
    out["c1__f9_base"] = (f9 <= 11.0).astype(int)
    out["c1__f7_L2_L3"] = f7.isin(["L2", "L3"]).astype(int)
    out["c1__f1_low_f3_mid"] = ((f1 < 43.0) & (f3 <= -13.0)).astype(int)
    out["c1__f5_m3188_f3_mid"] = (((f5 - (-31.88)).abs() < 0.05) & (f3 <= -9.0) & (f6 <= -33.0)).astype(int)

    # c0 evidence
    out["c0__f3_high"] = (f3 > -8.5).astype(int)
    out["c0__f6_high"] = (f6 > -33.0).astype(int)
    out["c0__f9_high"] = (f9 > 11.0).astype(int)
    out["c0__f7_L5_L6"] = f7.isin(["L5", "L6"]).astype(int)
    out["c0__f5_m2896_f3_high"] = (((f5 - (-28.96)).abs() < 0.05) & (f3 > -10.0)).astype(int)
    out["c0__f5_m2993"] = ((f5 - (-29.93)).abs() < 0.05).astype(int)
    out["c0__f4_extreme_low"] = (f4 < 2.0).astype(int)
    return out
