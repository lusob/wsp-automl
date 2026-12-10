import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f13, f14, f12, f5, f9 = df["f1"], df["f13"], df["f14"], df["f12"], df["f5"], df["f9"]

    # c0 evidence
    out["c0__f14_low"] = (f14 < -18.4).astype(int)
    out["c0__f14_very_low"] = (f14 < -19.3).astype(int)
    out["c0__f13_mid"] = ((f13 > -34.5) & (f13 < -30.5)).astype(int)
    out["c0__f1_mid"] = ((f1 > 6.0) & (f1 < 12.0)).astype(int)
    out["c0__f14_low_and_f13_mid"] = ((f14 < -18.4) & (f13 > -34.5) & (f13 < -30.5)).astype(int)
    out["c0__f5_flat"] = (f5 > -16.35).astype(int)

    # c1 evidence
    out["c1__f14_high"] = (f14 > -18.0).astype(int)
    out["c1__f14_very_high"] = (f14 > -15.0).astype(int)
    out["c1__f13_extreme"] = ((f13 < -35.0) | (f13 > -30.0)).astype(int)
    out["c1__f1_extreme"] = ((f1 > 12.5) | ((f1 > 0.5) & (f1 < 5.5))).astype(int)
    out["c1__f5_low"] = (f5 < -16.35).astype(int)
    out["c1__f12_very_low"] = (f12 < -12.0).astype(int)
    return out
