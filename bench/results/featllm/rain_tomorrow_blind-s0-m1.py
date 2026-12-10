import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f13_very_low"] = (df["f13"] < -19).astype(int)
    out["c1__f5_below_floor"] = (df["f5"] < -16.1).astype(int)
    out["c1__f3_low"] = (df["f3"] < -24).astype(int)
    out["c1__f10_low"] = (df["f10"] < 48.5).astype(int)
    out["c1__f12_mid"] = ((df["f12"] > -5.7) & (df["f12"] < -3.0)).astype(int)
    out["c1__f9_low"] = (df["f9"] < 460).astype(int)
    out["c1__f11_high_f13_low"] = ((df["f11"] > 52) & (df["f13"] < -19)).astype(int)
    # c0 evidence
    out["c0__f13_at_floor"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_at_floor"] = (df["f5"] >= -16.02).astype(int)
    out["c0__f12_very_low"] = (df["f12"] < -6.0).astype(int)
    out["c0__f4_very_low"] = (df["f4"] < -30).astype(int)
    out["c0__f3_high"] = (df["f3"] > -21).astype(int)
    out["c0__f10_high"] = (df["f10"] > 51).astype(int)
    out["c0__f9_high"] = (df["f9"] > 463.5).astype(int)
    return out
