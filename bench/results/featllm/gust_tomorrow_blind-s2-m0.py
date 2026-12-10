import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__low_f2"] = (df["f2"] < 37.05).astype(int)
    out["c1__low_f14"] = (df["f14"] < -29.4).astype(int)
    out["c1__low_f7"] = (df["f7"] < -40.9).astype(int)
    out["c1__high_f6"] = (df["f6"] >= 15.9).astype(int)
    out["c1__low_f10"] = (df["f10"] < 46.0).astype(int)
    out["c1__low_f2_and_f14"] = ((df["f2"] < 37.1) & (df["f14"] < -28.0)).astype(int)
    # c0 evidence
    out["c0__high_f2"] = (df["f2"] > 37.2).astype(int)
    out["c0__high_f14"] = (df["f14"] > -28.0).astype(int)
    out["c0__high_f7"] = (df["f7"] > -40.0).astype(int)
    out["c0__low_f6"] = (df["f6"] < 13.0).astype(int)
    out["c0__high_f2_and_f14"] = ((df["f2"] > 37.1) & (df["f14"] > -30.0)).astype(int)
    out["c0__high_f13"] = (df["f13"] < -30.0).astype(int) * (df["f2"] > 37.0).astype(int)
    return out
