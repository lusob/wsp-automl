import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__low_f14"] = (df["f14"] < -32.5).astype(int)
    out["c1__low_f2"] = (df["f2"] < 36.3).astype(int)
    out["c1__low_f13"] = (df["f13"] < -33.3).astype(int)
    out["c1__high_f7"] = (df["f7"] > -39.7).astype(int)
    out["c1__f11_mid_low"] = (df["f11"] < 51.0).astype(int)
    out["c1__low_f2_and_f14"] = ((df["f2"] < 36.75) & (df["f14"] < -31.0)).astype(int)
    out["c1__high_f3"] = (df["f3"] > -497.0).astype(int)

    # Evidence for c0
    out["c0__high_f14"] = (df["f14"] > -30.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 37.05).astype(int)
    out["c0__high_f13"] = (df["f13"] > -31.0).astype(int)
    out["c0__low_f7"] = (df["f7"] < -40.0).astype(int)
    out["c0__high_f11"] = (df["f11"] > 54.0).astype(int)
    out["c0__low_f3"] = (df["f3"] < -500.0).astype(int)
    out["c0__low_f10"] = (df["f10"] < 45.0).astype(int)

    return out
