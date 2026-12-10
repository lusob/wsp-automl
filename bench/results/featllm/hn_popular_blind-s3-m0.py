import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1 = df["f1"]; f2 = df["f2"]; f3 = df["f3"]; f4 = df["f4"]
    f5 = df["f5"]; f6 = df["f6"]; f7 = df["f7"].astype(str)

    # c1 evidence
    out["c1__level_L3"] = (f7 == "L3").astype(int)
    out["c1__f1_high"] = (f1 >= 44).astype(int)
    out["c1__f4_low"] = (f4 < 4).astype(int)
    out["c1__f3_mid_negative"] = ((f3 >= -16.5) & (f3 <= -12.5)).astype(int)
    out["c1__f5_mid_band"] = ((f5 >= -32.0) & (f5 <= -30.5)).astype(int)
    out["c1__f6_elevated"] = (f6 > -33).astype(int)
    out["c1__L3_f1high_f4low"] = ((f7 == "L3") & (f1 >= 44) & (f4 < 4.5)).astype(int)

    # c0 evidence
    out["c0__level_not_L3"] = (f7 != "L3").astype(int)
    out["c0__f1_low"] = (f1 < 42).astype(int)
    out["c0__f2_high"] = (f2 > 45).astype(int)
    out["c0__f3_less_negative"] = (f3 > -10).astype(int)
    out["c0__f5_high"] = (f5 >= -29.5).astype(int)
    out["c0__f4_midrange"] = ((f4 >= 5) & (f4 <= 12)).astype(int)
    out["c0__f4_very_high"] = (f4 > 16).astype(int)
    return out
