import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f2"] = (df["f2"] < 36.8).astype(int)
    out["c0__high_f3"] = (df["f3"] > -497.0).astype(int)
    out["c0__low_f9"] = (df["f9"] < 41.5).astype(int)
    out["c0__high_f6"] = (df["f6"] >= 17.5).astype(int)
    out["c0__low_f14"] = (df["f14"] < -16.5).astype(int)
    out["c0__low_f7"] = (df["f7"] < -40.0).astype(int)
    out["c0__high_f11"] = (df["f11"] > 53.0).astype(int)
    out["c0__low_f5"] = (df["f5"] < -16.4).astype(int)
    # c1 evidence
    out["c1__high_f2"] = (df["f2"] > 37.0).astype(int)
    out["c1__low_f3"] = (df["f3"] < -498.0).astype(int)
    out["c1__high_f9"] = (df["f9"] > 42.5).astype(int)
    out["c1__low_f6"] = (df["f6"] <= 14.5).astype(int)
    out["c1__high_f14"] = (df["f14"] > -16.0).astype(int)
    out["c1__low_f11"] = (df["f11"] < 52.0).astype(int)
    out["c1__high_f8"] = (df["f8"] > 34.5).astype(int)
    out["c1__f5_at_floor"] = (df["f5"] >= -16.0).astype(int)
    return out
