import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c0
    out["c0__low_f1"] = (df["f1"] < 2.0).astype(int)
    out["c0__low_f2"] = (df["f2"] < 37.1).astype(int)
    out["c0__low_f9"] = (df["f9"] < 40.0).astype(int)
    out["c0__low_f13"] = (df["f13"] < -31.5).astype(int)
    out["c0__low_f14"] = (df["f14"] < -16.7).astype(int)
    out["c0__low_f12"] = (df["f12"] < -8.4).astype(int)
    out["c0__high_f10_low_f2"] = ((df["f10"] > 53.0) & (df["f2"] < 37.1)).astype(int)
    out["c0__low_f1_or_f9_and_f2"] = (((df["f1"] < 2.0) | (df["f9"] < 40.0)) & (df["f2"] < 37.1)).astype(int)

    # Evidence for c1
    out["c1__high_f1"] = (df["f1"] > 9.0).astype(int)
    out["c1__high_f2"] = (df["f2"] > 37.1).astype(int)
    out["c1__high_f9"] = (df["f9"] > 42.0).astype(int)
    out["c1__high_f13"] = (df["f13"] > -31.0).astype(int)
    out["c1__high_f14"] = (df["f14"] > -16.0).astype(int)
    out["c1__high_f12"] = (df["f12"] > -8.0).astype(int)
    out["c1__low_f10"] = (df["f10"] < 48.0).astype(int)
    out["c1__high_f6"] = (df["f6"] > 16.5).astype(int)

    return out
