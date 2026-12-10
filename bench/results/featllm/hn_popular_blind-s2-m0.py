import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1 = df["f1"]; f3 = df["f3"]; f4 = df["f4"]; f5 = df["f5"]
    f6 = df["f6"]; f7 = df["f7"].astype(str); f9 = df["f9"]

    # c1 evidence
    out["c1__f1_low"] = (f1 < 43).astype(int)
    out["c1__f3_mid_neg"] = ((f3 <= -9.0) & (f3 >= -16.0)).astype(int)
    out["c1__f3_around_11_14"] = ((f3 <= -11.0) & (f3 >= -14.0)).astype(int)
    out["c1__f6_low"] = (f6 < -33).astype(int)
    out["c1__f5_high_L5"] = ((f5 > -28.5) & (f7 == "L5")).astype(int)
    out["c1__f4_low_f3_mid"] = ((f4 < 6) & (f3 <= -9.0) & (f3 >= -14.0)).astype(int)

    # c0 evidence
    out["c0__f3_high"] = (f3 > -8.5).astype(int)
    out["c0__f6_high"] = (f6 > -33).astype(int)
    out["c0__f9_high"] = (f9 > 15).astype(int)
    out["c0__f7_L6"] = (f7 == "L6").astype(int)
    out["c0__L5_f5_low"] = ((f7 == "L5") & (f5 < -28.5)).astype(int)
    out["c0__f1_high_f3_high"] = ((f1 > 43) & (f3 > -10)).astype(int)
    out["c0__f3_very_low"] = (f3 < -16).astype(int)
    return out
