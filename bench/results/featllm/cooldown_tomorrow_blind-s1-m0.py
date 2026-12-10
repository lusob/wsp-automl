import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c0
    out["c0__low_f2"] = (df["f2"] < 36.4).astype(int)
    out["c0__high_f6"] = (df["f6"] >= 17.5).astype(int)
    out["c0__low_f9"] = (df["f9"] < 41.6).astype(int)
    out["c0__high_f11"] = (df["f11"] > 53.0).astype(int)
    out["c0__low_f14"] = (df["f14"] < -16.5).astype(int)
    out["c0__low_f7"] = (df["f7"] < -40.1).astype(int)
    out["c0__low_f9_high_f11"] = ((df["f9"] < 41.6) & (df["f11"] > 53.0)).astype(int)
    out["c0__f6max_f14low"] = ((df["f6"] >= 17.5) & (df["f14"] < -16.0)).astype(int)

    # Evidence for c1
    out["c1__high_f2"] = (df["f2"] >= 36.9).astype(int)
    out["c1__low_f6"] = (df["f6"] <= 16.0).astype(int)
    out["c1__high_f9"] = (df["f9"] >= 42.5).astype(int)
    out["c1__low_f11"] = (df["f11"] < 52.0).astype(int)
    out["c1__high_f14"] = (df["f14"] > -16.0).astype(int)
    out["c1__high_f8"] = (df["f8"] > 34.3).astype(int)
    out["c1__high_f7"] = (df["f7"] > -39.7).astype(int)
    out["c1__f5_at_floor"] = (df["f5"] <= -15.98).astype(int) & (df["f5"] >= -16.0).astype(int)

    return out
