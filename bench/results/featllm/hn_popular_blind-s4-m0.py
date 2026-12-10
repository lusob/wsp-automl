import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f3, f4, f5, f6, f7, f8, f9 = df["f3"], df["f4"], df["f5"], df["f6"], df["f7"], df["f8"], df["f9"]

    # c1 evidence
    out["c1__f7_is_L3"] = (f7 == "L3").astype(int)
    out["c1__f6_low"] = (f6 < -33).astype(int)
    out["c1__f9_base"] = (f9 < 15).astype(int)
    out["c1__f4_mid"] = (f4.between(5, 12)).astype(int)
    out["c1__f5_mid"] = (f5.between(-32.0, -29.5)).astype(int)
    out["c1__f3_mid"] = (f3.between(-14.0, -8.0)).astype(int)
    out["c1__core_combo"] = ((f7 == "L3") & (f6 < -33) & (f9 < 15)
                             & f4.between(5, 12) & f5.between(-32.0, -29.5)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = (f7.notna() & (f7 != "L3")).astype(int)
    out["c0__f6_high"] = (f6 > -33).astype(int)
    out["c0__f9_high"] = (f9 > 15).astype(int)
    out["c0__f8_low"] = (f8 < -45).astype(int)
    out["c0__f4_low_or_high"] = ((f4 < 5) | (f4 > 13)).astype(int)
    out["c0__f5_high"] = (f5 > -29.5).astype(int)
    out["c0__f5_very_low"] = (f5 < -32.5).astype(int)
    out["c0__f3_extreme_low"] = (f3 < -14.5).astype(int)
    return out
