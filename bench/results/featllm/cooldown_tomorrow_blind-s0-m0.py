import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__low_f1"] = (df["f1"] < 2.0).astype(int)
    out["c0__low_f2"] = (df["f2"] < 37.1).astype(int)
    out["c0__low_f12"] = (df["f12"] < -10.0).astype(int)
    out["c0__low_f13"] = (df["f13"] < -31.5).astype(int)
    out["c0__low_f5"] = (df["f5"] < -16.5).astype(int)
    out["c0__high_f10"] = (df["f10"] > 50.0).astype(int)
    out["c0__lowf2_highf10"] = ((df["f2"] < 37.1) & (df["f10"] > 50.0) & (df["f12"] < -8.0)).astype(int)
    # c1 evidence
    out["c1__high_f1"] = (df["f1"] > 9.0).astype(int)
    out["c1__high_f12"] = (df["f12"] > -8.0).astype(int)
    out["c1__high_f13"] = (df["f13"] > -31.0).astype(int)
    out["c1__high_f2"] = (df["f2"] > 37.15).astype(int)
    out["c1__low_f10"] = (df["f10"] < 47.0).astype(int)
    out["c1__high_f11"] = (df["f11"] > 54.5).astype(int)
    out["c1__mid_f1_highf2"] = ((df["f1"] > 2.5) & (df["f2"] > 36.9)).astype(int)
    return out
