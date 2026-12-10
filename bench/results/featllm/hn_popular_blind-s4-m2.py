import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f3, f4, f5, f6 = df["f3"], df["f4"], df["f5"], df["f6"]
    f7, f8, f9, f2 = df["f7"], df["f8"], df["f9"], df["f2"]

    # c1 evidence
    out["c1__f7_L3"] = (f7 == "L3").astype(int)
    out["c1__f4_mid"] = ((f4 >= 5.0) & (f4 <= 12.0)).astype(int)
    out["c1__f5_mid"] = ((f5 >= -32.0) & (f5 <= -29.5)).astype(int)
    out["c1__f3_mid"] = ((f3 >= -14.0) & (f3 <= -5.5)).astype(int)
    out["c1__base_profile"] = ((f6 < -33) & (f9 < 15) & (f8 > -45) & (f2 < 50)).astype(int)
    out["c1__core_combo"] = ((f7 == "L3") & (f4 >= 5.0) & (f4 <= 12.0)
                             & (f5 >= -32.0) & (f5 <= -29.5) & (f6 < -33)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = (f7.notna() & (f7 != "L3")).astype(int)
    out["c0__f6_high"] = (f6 > -33).astype(int)
    out["c0__f9_high"] = (f9 > 15).astype(int)
    out["c0__f4_extreme"] = ((f4 < 5.0) | (f4 > 12.5)).astype(int)
    out["c0__f3_very_low"] = (f3 < -14.5).astype(int)
    out["c0__f5_edge"] = ((f5 > -29.5) | (f5 < -32.5)).astype(int)
    out["c0__f8_or_f2_unusual"] = ((f8 < -45) | (f2 > 50)).astype(int)
    return out
