import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1 = df["f1"]; f3 = df["f3"]; f4 = df["f4"]; f5 = df["f5"]
    f6 = df["f6"]; f7 = df["f7"].astype(str); f9 = df["f9"]

    # c1 evidence
    out["c1__f5_mid"] = ((f5 > -31.4) & (f5 < -29.4)).astype(int)
    out["c1__f6_high"] = (f6 > -33.0).astype(int)
    out["c1__f7_not_L3"] = (df["f7"].notna() & (f7 != "L3")).astype(int)
    out["c1__f3_high"] = (f3 > -11.0).astype(int)
    out["c1__f3_high_f5_mid"] = ((f3 > -11.0) & (f5 > -31.4) & (f5 < -29.4)).astype(int)
    out["c1__f7_L0_L5"] = (f7.isin(["L0", "L5"])).astype(int)
    out["c1__f9_high_f3_high"] = ((f9 > 15) & (f3 > -12)).astype(int)

    # c0 evidence
    out["c0__f5_extreme"] = ((f5 <= -31.4) | (f5 >= -29.4)).astype(int)
    out["c0__f3_low"] = (f3 < -11.0).astype(int)
    out["c0__f7_L3"] = (f7 == "L3").astype(int)
    out["c0__f6_low"] = (f6 < -33.0).astype(int)
    out["c0__f3_low_f6_low"] = ((f3 < -11.0) & (f6 < -33.0)).astype(int)
    out["c0__f5_low"] = (f5 <= -31.4).astype(int)
    out["c0__f1_high_f5_extreme"] = ((f1 > 43) & ((f5 <= -31.4) | (f5 >= -29.4))).astype(int)

    return out
