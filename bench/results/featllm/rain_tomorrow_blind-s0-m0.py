import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f13_low"] = (df["f13"] < -20.0).astype(int)
    out["c1__f13_very_low"] = (df["f13"] < -23.5).astype(int)
    out["c1__f5_low"] = (df["f5"] < -16.5).astype(int)
    out["c1__f10_low"] = (df["f10"] < 48.0).astype(int)
    out["c1__f3_low_f11_high"] = ((df["f3"] < -27.0) & (df["f11"] > 53.0)).astype(int)
    out["c1__f4_mid_f13_low"] = ((df["f4"] > -30.0) & (df["f13"] < -19.0)).astype(int)

    # c0 evidence
    out["c0__f13_baseline"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_baseline"] = (df["f5"] >= -16.0).astype(int)
    out["c0__f4_very_low"] = (df["f4"] < -30.0).astype(int)
    out["c0__f13_high_f6_high"] = ((df["f13"] > -18.0) & (df["f6"] >= 17.0)).astype(int)
    out["c0__f10_high_f13_high"] = ((df["f10"] > 50.0) & (df["f13"] > -18.0)).astype(int)
    out["c0__f12_very_low"] = (df["f12"] < -7.0).astype(int)

    return out
