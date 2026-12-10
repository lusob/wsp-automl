import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__low_f2"] = (df["f2"] < 37.0).astype(int)
    out["c1__high_f4"] = (df["f4"] > -21.0).astype(int)
    out["c1__very_low_f3"] = (df["f3"] < -28.0).astype(int)
    out["c1__low_f5"] = (df["f5"] < -17.0).astype(int)
    out["c1__low_f13"] = (df["f13"] < -20.0).astype(int)
    out["c1__low_f10"] = (df["f10"] < 45.0).astype(int)
    out["c1__low_f2_and_f13"] = ((df["f2"] < 37.3) & (df["f13"] < -17.0)).astype(int)
    # c0 evidence
    out["c0__f13_floor"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_floor"] = (df["f5"] > -16.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 37.6).astype(int)
    out["c0__very_low_f4"] = (df["f4"] < -28.0).astype(int)
    out["c0__low_f7"] = (df["f7"] < -40.0).astype(int)
    out["c0__high_f2_floor_f13"] = ((df["f2"] > 37.2) & (df["f13"] > -18.0)).astype(int)
    return out
