import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f13"] = (df["f13"] < -20.0).fillna(False).astype(int)
    out["c1__very_low_f13"] = ((df["f13"] < -22.0) & (df["f13"] > -26.0)).fillna(False).astype(int)
    out["c1__f6_min"] = (df["f6"] < 13.0).fillna(False).astype(int)
    out["c1__low_f10"] = (df["f10"] < 45.0).fillna(False).astype(int)
    out["c1__f5_below_16_1"] = (df["f5"] < -16.2).fillna(False).astype(int)
    out["c1__very_low_f3"] = (df["f3"] < -29.0).fillna(False).astype(int)

    # c0 evidence
    out["c0__f13_ceiling"] = (df["f13"] > -17.0).fillna(False).astype(int)
    out["c0__f5_ceiling"] = (df["f5"] > -16.005).fillna(False).astype(int)
    out["c0__f6_max"] = (df["f6"] > 19.0).fillna(False).astype(int)
    out["c0__very_low_f4"] = (df["f4"] < -30.0).fillna(False).astype(int)
    out["c0__high_f10"] = (df["f10"] > 50.0).fillna(False).astype(int)
    out["c0__high_f11"] = (df["f11"] > 55.5).fillna(False).astype(int)

    return out
