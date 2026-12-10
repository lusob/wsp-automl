import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f3, f4, f5, f6, f9 = df["f1"], df["f3"], df["f4"], df["f5"], df["f6"], df["f9"]
    f7 = df["f7"].astype(str)

    # c1 evidence
    out["c1__f5_very_low"] = (f5 <= -33.0).astype(int)
    out["c1__f3_high_f4_high"] = ((f3 >= -6.5) & (f4 >= 13.0)).astype(int)
    out["c1__f3_very_low_f4_low"] = ((f3 <= -15.5) & (f3 >= -16.5) & (f4 <= 7.0)).astype(int)
    out["c1__L3_f5_low"] = ((f7 == "L3") & (f5 <= -31.5)).astype(int)
    out["c1__L3_base_f6_f9"] = ((f7 == "L3") & (np.isclose(f6, -34.01)) & (np.isclose(f9, 10.16))).astype(int)
    out["c1__f3_extreme"] = ((f3 >= -7.3) | (f3 <= -15.5)).astype(int)

    # c0 evidence
    out["c0__f7_not_L3"] = ((f7 != "L3") & df["f7"].notna()).astype(int)
    out["c0__f5_high"] = (f5 >= -29.5).astype(int)
    out["c0__f6_not_base"] = (f6 > -33.0).astype(int)
    out["c0__f9_not_base"] = (f9 > 12.0).astype(int)
    out["c0__f3_mid"] = ((f3 > -14.5) & (f3 < -10.3)).astype(int)
    out["c0__f1_low_f5_mid"] = ((f1 < 43.0) & (f5 > -33.0)).astype(int)
    out["c0__f3_high_f4_low"] = ((f3 >= -6.5) & (f4 < 5.0)).astype(int)
    return out
