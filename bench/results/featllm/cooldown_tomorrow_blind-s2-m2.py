import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f5, f6 = df["f1"], df["f2"], df["f5"], df["f6"]
    f10, f12, f13, f14 = df["f10"], df["f12"], df["f13"], df["f14"]

    # c0 evidence
    out["c0__f14_very_low"] = (f14 < -18.4).astype(int)
    out["c0__f5_near_baseline"] = (f5 >= -16.35).astype(int)
    out["c0__f2_mid"] = ((f2 >= 36.6) & (f2 <= 37.2)).astype(int)
    out["c0__f13_mid"] = ((f13 >= -34.1) & (f13 <= -30.9)).astype(int)
    out["c0__f12_mid"] = ((f12 > -12.0) & (f12 < -5.5)).astype(int)
    out["c0__f14_low_and_f5_base"] = ((f14 < -18.0) & (f5 >= -16.35)).astype(int)

    # c1 evidence
    out["c1__f14_high"] = (f14 > -18.0).astype(int)
    out["c1__f5_depressed"] = (f5 < -16.35).astype(int)
    out["c1__f13_extreme"] = ((f13 < -35.0) | (f13 > -30.0)).astype(int)
    out["c1__f2_extreme"] = ((f2 > 37.25) | (f2 < 36.5)).astype(int)
    out["c1__f12_very_low"] = (f12 <= -12.2).astype(int)
    out["c1__f14_much_higher"] = (f14 > -15.0).astype(int)

    return out
