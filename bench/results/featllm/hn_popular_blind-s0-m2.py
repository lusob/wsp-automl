import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f3 = pd.to_numeric(df["f3"], errors="coerce")
    f4 = pd.to_numeric(df["f4"], errors="coerce")
    f5 = pd.to_numeric(df["f5"], errors="coerce")
    f6 = pd.to_numeric(df["f6"], errors="coerce")
    f9 = pd.to_numeric(df["f9"], errors="coerce")
    f7 = df["f7"].astype(str)

    # c1 evidence
    out["c1__f7_is_L3"] = (f7 == "L3").astype(int)
    out["c1__f5_very_low"] = (f5 <= -33.0).astype(int)
    out["c1__f5_low"] = (f5 <= -30.5).astype(int)
    out["c1__f6_base"] = (f6 <= -33.5).astype(int)
    out["c1__f9_base"] = (f9 <= 12.0).astype(int)
    out["c1__L3_and_low_f5"] = ((f7 == "L3") & (f5 <= -31.5)).astype(int)
    out["c1__f3_high_f5_low"] = ((f3 >= -7.5) & (f5 <= -31.5)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = (f7 != "L3").astype(int)
    out["c0__f5_high"] = (f5 >= -29.5).astype(int)
    out["c0__f9_high"] = (f9 > 15.0).astype(int)
    out["c0__f6_high"] = (f6 > -33.0).astype(int)
    out["c0__f3_mid"] = ((f3 >= -13.5) & (f3 <= -10.3)).astype(int)
    out["c0__f4_negative"] = (f4 < 3.0).astype(int)
    out["c0__f5_high_or_notL3"] = ((f5 >= -29.5) | (f7 != "L3")).astype(int)
    return out
